//! All-linear LoRA target integration tests (CPU training, checkpointing, and CUDA NF4).

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::finetune::instruct_corpus::InstructSample;
use crate::finetune::instruct_trainer::{
    InstructEpochMetrics, InstructTrainer, InstructTrainingConfig,
};

#[test]
fn check_supported_accepts_default_subsets_and_all_linear_and_refuses_empty() {
    assert!(LoraModule::check_supported(&LoraModule::default_targets()).is_ok());
    let shuffled = [LoraModule::VProj, LoraModule::QProj, LoraModule::QProj];
    assert!(LoraModule::check_supported(&shuffled).is_ok());
    assert!(LoraModule::check_supported(&LoraModule::ALL).is_ok());
    assert!(LoraModule::check_supported(&[LoraModule::QProj, LoraModule::KProj]).is_ok());
    assert!(LoraModule::check_supported(&[LoraModule::DownProj]).is_ok());
    let err = LoraModule::check_supported(&[]).expect_err("empty target list must be refused");
    assert!(err.to_string().contains("not supported"), "wrong refusal, got: {err}");
    assert!(err.to_string().contains("empty"), "must name empty, got: {err}");
}

#[test]
fn pipeline_new_refuses_empty_targets_and_accepts_all_linear_and_subsets() {
    let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
    let empty_cfg = InstructConfig {
        lora_rank: 4,
        lora_target_modules: Vec::new(),
        ..InstructConfig::default()
    };
    let err = InstructPipeline::new(&model_config, empty_cfg)
        .err()
        .expect("empty targets must be refused");
    assert!(err.to_string().contains("empty"), "wrong refusal, got: {err}");

    for (targets, per_layer) in [
        (LoraModule::default_targets(), 2),
        (vec![LoraModule::QProj, LoraModule::KProj], 2),
        (vec![LoraModule::GateProj, LoraModule::UpProj, LoraModule::DownProj], 3),
        (LoraModule::ALL.to_vec(), 7),
    ] {
        let config = InstructConfig {
            lora_rank: 4,
            lora_target_modules: targets.clone(),
            ..InstructConfig::default()
        };
        let pipeline = InstructPipeline::new(&model_config, config)
            .unwrap_or_else(|e| panic!("{targets:?} must build: {e}"));
        assert_eq!(
            pipeline.lora_layers.len(),
            per_layer * model_config.num_hidden_layers,
            "{targets:?}"
        );
    }
}

#[test]
fn train_step_all_linear_updates_all_seven_projections() {
    let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
    let config = InstructConfig {
        lora_rank: 4,
        lora_alpha: 8.0,
        learning_rate: 1e-2,
        max_seq_len: 64,
        gradient_clip_norm: None,
        lora_target_modules: LoraModule::ALL.to_vec(),
        ..InstructConfig::default()
    };
    let mut pipeline = InstructPipeline::new(&model_config, config).expect("all-linear");
    assert_eq!(pipeline.lora_layers.len(), 7 * model_config.num_hidden_layers);

    let first = pipeline.train_step(&[1, 2, 3], &[4, 5, 6]).expect("step 1");
    let mut last = first.loss;
    for _ in 0..8 {
        last = pipeline.train_step(&[1, 2, 3], &[4, 5, 6]).expect("step").loss;
    }
    assert!(last < first.loss, "loss did not drop: {} -> {}", first.loss, last);
    for (i, layer) in pipeline.lora_layers.iter().enumerate() {
        let max_b = layer.lora_b().data().iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_b > 1e-5, "adapter {i} ({:?}) lora_b stayed zero", layer.target());
    }
}

#[test]
fn save_checkpoint_writes_all_linear_projection_names() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_config = TransformerConfig::tiny();
    let instruct_config = InstructConfig {
        lora_rank: 4,
        max_seq_len: 32,
        lora_target_modules: LoraModule::ALL.to_vec(),
        ..InstructConfig::default()
    };
    let pipeline = InstructPipeline::new(&model_config, instruct_config).expect("pipeline");
    let corpus: Vec<InstructSample> = (0..10)
        .map(|i| InstructSample {
            instruction: format!("Write function {i}"),
            response: format!("def func_{i}():\n    return {i}"),
            system: None,
            metadata: None,
        })
        .collect();
    let config = InstructTrainingConfig { epochs: 1, seed: 7, ..Default::default() };
    let mut trainer = InstructTrainer::new(pipeline, corpus, config).expect("trainer");
    let metrics = InstructEpochMetrics {
        epoch: 0,
        train_loss: 1.0,
        train_perplexity: 2.0,
        val_loss: 1.5,
        val_perplexity: 4.0,
        learning_rate: 1e-4,
        epoch_time_ms: 0,
        samples_per_sec: 0.0,
    };
    trainer.save_checkpoint(tmp.path(), 0, &metrics).expect("save_checkpoint");
    let bytes = std::fs::read(tmp.path().join("model.safetensors")).expect("read safetensors");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("parse safetensors");
    assert_eq!(st.len(), 2 * 7 * model_config.num_hidden_layers);
    for layer in 0..model_config.num_hidden_layers {
        for m in LoraModule::ALL {
            assert!(st.tensor(&format!("lora.{layer}.{}.lora_a", m.name())).is_ok());
            assert!(st.tensor(&format!("lora.{layer}.{}.lora_b", m.name())).is_ok());
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_nf4_all_linear_trains_and_syncs_all_seven_modules() {
    if !trueno_gpu::driver::cuda_available() {
        return;
    }
    let cfg = TransformerConfig {
        hidden_size: 64,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        num_hidden_layers: 1,
        vocab_size: 64,
        max_position_embeddings: 16,
        rms_norm_eps: 1e-6,
        use_bias: false,
        ..TransformerConfig::qwen2_0_5b()
    };
    let icfg = InstructConfig {
        lora_rank: 4,
        lora_alpha: 8.0,
        learning_rate: 5e-2,
        epochs: 1,
        max_seq_len: 8,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: true,
        lora_target_modules: LoraModule::ALL.to_vec(),
        lora_dropout: 0.0,
    };
    let mut p = InstructPipeline::new(&cfg, icfg).expect("cuda all-linear pipeline");
    assert!(p.is_cuda(), "CUDA NF4 must initialize");
    assert_eq!(p.lora_layers().len(), 7);

    for _ in 0..3 {
        let r = p.train_step(&[1, 2, 3, 4], &[5, 6, 7, 8]).expect("cuda step");
        assert!(r.loss.is_finite(), "loss must be finite: {}", r.loss);
    }
    p.sync_lora_to_cpu();
    for (i, l) in p.lora_layers().iter().enumerate() {
        let max_b = l.lora_b().data().iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_b > 1e-6, "GPU adapter {i} ({:?}) stayed zero after sync", l.target());
    }
}
