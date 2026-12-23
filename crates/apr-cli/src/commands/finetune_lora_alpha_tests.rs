use super::cli_lora_alpha_or;

#[test]
fn absent_flag_keeps_the_planned_alpha() {
    let got = cli_lora_alpha_or(64.0, None).expect("no flag must not fail");
    assert_eq!(got, 64.0);
}

#[test]
fn given_flag_value_replaces_the_planned_alpha() {
    // The value the user typed is the value the run trains with.
    let got = cli_lora_alpha_or(64.0, Some(8.0)).expect("positive alpha must be accepted");
    assert_eq!(got, 8.0);
}

#[test]
fn zero_negative_and_non_finite_alpha_are_refused() {
    for bad in [0.0_f32, -4.0, f32::NAN, f32::INFINITY] {
        assert!(
            cli_lora_alpha_or(64.0, Some(bad)).is_err(),
            "--lora-alpha {bad} must be refused"
        );
    }
}

#[cfg(feature = "training")]
#[test]
fn lora_alpha_flows_verbatim_into_instruct_config_and_checkpoint_metadata() {
    use super::{build_instruct_config, resolve_run_config, FinetuneMethod};
    use entrenar::finetune::instruct_pipeline::{InstructPipeline, LoraModule};
    use entrenar::finetune::instruct_trainer::{InstructTrainer, InstructTrainingConfig};
    use entrenar::transformer::TransformerConfig;

    let mut opt = resolve_run_config(1_000_000_000, 16.0, FinetuneMethod::LoRA, Some(4)).unwrap();
    assert_eq!(opt.alpha, 8.0);
    opt.alpha = cli_lora_alpha_or(opt.alpha, Some(12.5)).unwrap();
    let cfg = build_instruct_config(
        &opt,
        1e-4,
        1,
        Some(128),
        vec![LoraModule::QProj, LoraModule::VProj],
    );
    assert_eq!(cfg.lora_alpha, 12.5);

    let mc = TransformerConfig::tiny();
    let pipe = InstructPipeline::new(&mc, cfg).expect("pipeline");
    let dir = tempfile::tempdir().expect("tempdir");
    let tc = InstructTrainingConfig {
        epochs: 1,
        checkpoint_dir: dir.path().into(),
        ..Default::default()
    };
    let s = serde_json::from_str(r#"{"instruction":"a","response":"b"}"#).expect("sample");
    let mut tr = InstructTrainer::new(pipe, vec![s; 2], tc).expect("trainer");
    tr.train().expect("train");
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("best/metadata.json")).expect("metadata.json"),
    )
    .expect("json");
    assert_eq!(meta["lora_rank"], 4);
    assert_eq!(meta["lora_alpha"], 12.5);
}
