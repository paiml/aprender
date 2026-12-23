//! A run that cannot learn anything fails, and writes no checkpoint (#6532).

use super::*;
use crate::finetune::instruct_pipeline::InstructConfig;
use crate::transformer::TransformerConfig;

fn refusal(lora_rank: usize, max_seq_len: usize) -> String {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = InstructConfig { lora_rank, max_seq_len, ..InstructConfig::default() };
    let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
    let sample: InstructSample =
        serde_json::from_str(r#"{"instruction":"add","response":"three"}"#).expect("sample");
    let tcfg = InstructTrainingConfig {
        epochs: 1,
        checkpoint_dir: dir.path().join("checkpoints"),
        ..Default::default()
    };
    let mut trainer = InstructTrainer::new(pipe, vec![sample; 4], tcfg).expect("trainer");
    let err = trainer.train().expect_err("must not succeed").to_string();
    assert!(!dir.path().join("checkpoints").exists(), "a checkpoint was written: {err}");
    err
}

#[test]
fn no_response_token_inside_the_window_is_an_error() {
    let err = refusal(4, 2);
    assert!(err.contains("nothing to learn from") && err.contains("max_seq_len 2"), "{err}");
}

#[test]
fn a_pipeline_without_adapters_is_an_error() {
    let err = refusal(0, 128);
    assert!(err.contains("nothing to train"), "{err}");
}

#[test]
fn with_heldout_refuses_when_only_val_has_scorable_tokens() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = InstructConfig { lora_rank: 4, max_seq_len: 128, ..InstructConfig::default() };
    let pipe = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
    let mut unscorable: InstructSample =
        serde_json::from_str(r#"{"instruction":"x","response":"three"}"#).expect("sample");
    unscorable.instruction = "x".repeat(128);
    let scorable: InstructSample =
        serde_json::from_str(r#"{"instruction":"add","response":"three"}"#).expect("sample");
    let tcfg = InstructTrainingConfig {
        epochs: 1,
        checkpoint_dir: dir.path().join("checkpoints"),
        ..Default::default()
    };
    let mut trainer =
        InstructTrainer::with_heldout(pipe, vec![unscorable; 2], vec![scorable], tcfg)
            .expect("trainer");
    let err = trainer.train().expect_err("must refuse unscorable train split").to_string();
    assert!(err.contains("nothing to learn from") && err.contains("max_seq_len 128"), "{err}");
    assert!(!dir.path().join("checkpoints").exists(), "a checkpoint was written: {err}");
}
