use super::{build_instruct_config, cli_lora_dropout_or, plan_json_value};
use entrenar::finetune::instruct_pipeline::InstructPipeline;
use entrenar::transformer::TransformerConfig;
use entrenar_lora::{plan, MemoryPlanner, Method};

#[test]
fn accepts_valid_and_absent_lora_dropout() {
    assert_eq!(cli_lora_dropout_or(0.0, None).expect("none"), 0.0);
    for valid in [0.0_f32, 0.05, 0.5, 0.999] {
        assert_eq!(cli_lora_dropout_or(0.0, Some(valid)).expect("valid"), valid);
    }
}

#[test]
fn refuses_invalid_values_by_naming_lora_dropout() {
    for bad in [-0.1_f32, 1.0, 1.5, f32::NAN, f32::INFINITY] {
        let msg = cli_lora_dropout_or(0.0, Some(bad))
            .expect_err("bad")
            .to_string();
        assert!(msg.contains("lora-dropout"), "bad={bad}: {msg}");
    }
}

#[test]
fn wires_lora_dropout_to_instruct_config_layers_and_plan() {
    let mut config = plan(1_000_000_000, 24.0, Method::LoRA).expect("plan");
    config.method = Method::LoRA;
    let cfg = build_instruct_config(&config, 1e-4, 3, Some(256), 0.05);
    assert!((cfg.lora_dropout - 0.05).abs() < 1e-6);

    let pipeline = InstructPipeline::new(&TransformerConfig::tiny(), cfg).expect("pipeline");
    let layers = pipeline.lora_layers();
    assert!(!layers.is_empty() && layers.iter().all(|l| (l.dropout() - 0.05).abs() < 1e-6));

    let req = MemoryPlanner::new(1_000_000_000).estimate(config.method, config.rank);
    let base = plan_json_value(&config, &req, 1_000_000_000, 24.0, 3, 1e-4, true, 0.0);
    assert!(base.get("lora_dropout").is_none());
    let with_drop = plan_json_value(&config, &req, 1_000_000_000, 24.0, 3, 1e-4, true, 0.05);
    let got = with_drop["lora_dropout"]
        .as_f64()
        .expect("lora_dropout in plan");
    assert!((got - 0.05).abs() < 1e-6);
}
