//! Regression tests for `#10234` (APRENDER-VELOCITY-TRAINING-SPEC.md v1.1 Pillar 1):
//! - Explicit `BaseWeightStorage::{CpuBase, CudaNf4Base}` enum (zero empty-Vec hack)
//! - Tied and untied SafeTensors streaming `pread` fixtures with reusable bounded buffers
//! - Uncompressed APR v2 streaming `pread` fixture + compressed APR v2 `UnsupportedOperation` refusal
//! - Adapter-only LoRA checkpoint independence & `merge_lora_to_cpu` `UnsupportedOperation`
//! - `ClassifyPipeline` `CudaNf4Base` head preservation & typed CPU refusal
//! - Honest 7B CPU fallback fail-fast under `48 GiB` memory budget

use super::*;
use crate::error::Error;
use crate::finetune::base_weight_storage::{
    check_cpu_fp32_memory_budget_with_limit, estimate_cpu_fp32_host_bytes, BaseWeightStorage,
};
use crate::finetune::classify_pipeline::{ClassifyConfig, ClassifyPipeline};
use crate::finetune::instruct_corpus::InstructSample;
use crate::finetune::instruct_trainer::{
    InstructEpochMetrics, InstructTrainer, InstructTrainingConfig,
};
use crate::transformer::weights::{
    load_safetensors_weights, Architecture, StreamingAprReader, StreamingLayerScratch,
    StreamingSafetensorsReader, StreamingWeightSource,
};

fn tiny_config() -> TransformerConfig {
    TransformerConfig {
        hidden_size: 32,
        num_attention_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 64,
        num_hidden_layers: 3,
        vocab_size: 48,
        max_position_embeddings: 32,
        rms_norm_eps: 1e-6,
        use_bias: false,
        ..TransformerConfig::tiny()
    }
}

fn tiny_instruct_config(all_linear: bool) -> InstructConfig {
    InstructConfig {
        lora_rank: 4,
        lora_alpha: 8.0,
        learning_rate: 1e-4,
        epochs: 1,
        max_seq_len: 16,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: false,
        lora_target_modules: if all_linear {
            LoraModule::ALL.to_vec()
        } else {
            LoraModule::default_targets()
        },
        lora_dropout: 0.0,
    }
}

/// Write a tiny SafeTensors model directory (tied when `include_lm_head == false`,
/// untied when `include_lm_head == true`).
fn write_safetensors_fixture(dir: &Path, cfg: &TransformerConfig, include_lm_head: bool) {
    let h = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.num_kv_heads * cfg.head_dim();
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;

    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: String, shape: Vec<usize>, seed: f32| {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel).map(|i| seed + (i as f32) * 1e-4).collect();
        let bytes: Vec<u8> = bytemuck::cast_slice(&vals).to_vec();
        owned.push((name, shape, bytes));
    };

    push_f32("model.embed_tokens.weight".into(), vec![v, h], 0.1);
    push_f32("model.norm.weight".into(), vec![h], 1.0);
    if include_lm_head {
        push_f32("lm_head.weight".into(), vec![v, h], 0.25);
    }

    for i in 0..cfg.num_hidden_layers {
        let s = 0.01 * (i as f32 + 1.0);
        let p = format!("model.layers.{i}");
        push_f32(format!("{p}.input_layernorm.weight"), vec![h], 1.0 + s);
        push_f32(format!("{p}.post_attention_layernorm.weight"), vec![h], 1.0 - s);
        push_f32(format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], s);
        push_f32(format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h], s + 0.001);
        push_f32(format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h], s + 0.002);
        push_f32(format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], s + 0.003);
        push_f32(format!("{p}.mlp.gate_proj.weight"), vec![inter, h], s + 0.004);
        push_f32(format!("{p}.mlp.up_proj.weight"), vec![inter, h], s + 0.005);
        push_f32(format!("{p}.mlp.down_proj.weight"), vec![h, inter], s + 0.006);
    }

    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = owned
        .iter()
        .map(|(n, shape, bytes)| {
            (
                n.as_str(),
                safetensors::tensor::TensorView::new(
                    safetensors::tensor::Dtype::F32,
                    shape.clone(),
                    bytes,
                )
                .expect("valid view"),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), bytes).expect("write safetensors");
}

#[test]
fn streaming_safetensors_tied_and_untied_match_full_loader_with_bounded_buffers() {
    let cfg = tiny_config();
    let max_tensor_bytes = (cfg.intermediate_size * cfg.hidden_size)
        .max(cfg.vocab_size * cfg.hidden_size)
        * std::mem::size_of::<f32>();

    for include_lm_head in [false, true] {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_safetensors_fixture(tmp.path(), &cfg, include_lm_head);

        let full = load_safetensors_weights(tmp.path(), Architecture::Auto).expect("full load");
        let stream = StreamingSafetensorsReader::open(tmp.path(), &cfg).expect("streaming open");

        let (embed, norm, lm_head) = stream.load_global_tensors(&cfg).expect("global tensors");
        assert_eq!(
            embed.weight.data().as_slice(),
            full["model.embed_tokens.weight"].data().as_slice()
        );
        assert_eq!(norm.weight.data().as_slice(), full["model.norm.weight"].data().as_slice());
        assert_eq!(lm_head.is_some(), include_lm_head);
        if let Some(lm) = lm_head {
            assert_eq!(lm.data().as_slice(), full["lm_head.weight"].data().as_slice());
        }

        let mut scratch = StreamingLayerScratch::new();
        for i in 0..cfg.num_hidden_layers {
            stream.read_layer_into(i, &cfg, &mut scratch).expect("stream layer");
            let p = format!("model.layers.{i}");
            assert_eq!(
                scratch.w_q.as_slice(),
                full[&format!("{p}.self_attn.q_proj.weight")].data().as_slice().expect("w_q")
            );
            assert_eq!(
                scratch.w_down.as_slice(),
                full[&format!("{p}.mlp.down_proj.weight")].data().as_slice().expect("w_down")
            );
        }

        // Reusable raw_buf must stay bounded at <= 1 largest tensor (never grows with num_layers).
        assert!(
            scratch.raw_buf.capacity() <= max_tensor_bytes,
            "raw_buf capacity {} exceeded single-tensor bound {}",
            scratch.raw_buf.capacity(),
            max_tensor_bytes
        );
    }
}

#[test]
fn streaming_apr_uncompressed_matches_full_and_compressed_fails_closed() {
    use aprender::serialization::apr::AprWriter;

    let cfg = tiny_config();
    let tmp = tempfile::tempdir().expect("tempdir");
    let apr_path = tmp.path().join("tiny.apr");

    let h = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.num_kv_heads * cfg.head_dim();
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;

    let mut writer = AprWriter::new();
    let mut add = |name: &str, shape: Vec<usize>, seed: f32| {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel).map(|i| seed + (i as f32) * 1e-4).collect();
        writer.add_tensor_f32(name, shape, &vals);
    };
    add("model.embed_tokens.weight", vec![v, h], 0.1);
    add("model.norm.weight", vec![h], 1.0);
    for i in 0..cfg.num_hidden_layers {
        let s = 0.02 * (i as f32 + 1.0);
        let p = format!("model.layers.{i}");
        add(&format!("{p}.input_layernorm.weight"), vec![h], 1.0 + s);
        add(&format!("{p}.post_attention_layernorm.weight"), vec![h], 1.0 - s);
        add(&format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], s);
        add(&format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h], s + 0.001);
        add(&format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h], s + 0.002);
        add(&format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], s + 0.003);
        add(&format!("{p}.mlp.gate_proj.weight"), vec![inter, h], s + 0.004);
        add(&format!("{p}.mlp.up_proj.weight"), vec![inter, h], s + 0.005);
        add(&format!("{p}.mlp.down_proj.weight"), vec![h, inter], s + 0.006);
    }
    writer.write(&apr_path).expect("write uncompressed apr");

    let full = Transformer::from_apr(&apr_path, &cfg).expect("full from_apr");
    let stream = StreamingAprReader::open(&apr_path, &cfg).expect("streaming apr open");
    let (embed, norm, lm_head) = stream.load_global_tensors(&cfg).expect("global tensors");
    assert!(lm_head.is_none(), "tied APR fixture must keep lm_head=None");
    assert_eq!(embed.weight.data().as_slice(), full.embed_tokens.weight.data().as_slice());
    assert_eq!(norm.weight.data().as_slice(), full.norm.weight.data().as_slice());

    let mut scratch = StreamingLayerScratch::new();
    for i in 0..cfg.num_hidden_layers {
        stream.read_layer_into(i, &cfg, &mut scratch).expect("stream apr layer");
        assert_eq!(
            scratch.w_q.as_slice(),
            full.layers[i].self_attn.w_q.data().as_slice().expect("w_q")
        );
    }

    // Compressed APR v2 (LZ4 flag bit set) must fail closed with UnsupportedOperation.
    let mut raw_apr = std::fs::read(&apr_path).expect("read apr bytes");
    raw_apr[6] |= 0b0000_0001; // AprV2Flags::LZ4_COMPRESSED
    let compressed_path = tmp.path().join("tiny-lz4.apr");
    std::fs::write(&compressed_path, &raw_apr).expect("write lz4 flagged apr");
    let err = match StreamingAprReader::open(&compressed_path, &cfg) {
        Ok(_) => panic!("compressed APR must be rejected for streaming pread"),
        Err(e) => e,
    };
    assert!(
        matches!(err, Error::UnsupportedOperation(_)),
        "expected UnsupportedOperation for compressed APR, got: {err:?}"
    );
}

#[test]
fn base_weight_storage_cuda_nf4_typed_errors_and_checkpoint_independence() {
    let cfg = tiny_config();
    let mut pipeline = InstructPipeline::new(&cfg, tiny_instruct_config(true)).expect("pipeline");

    // CpuBase shares Rc base_weight without deep copy.
    assert!(!pipeline.is_cuda_nf4_base());
    assert!(std::ptr::eq(
        pipeline.lora_layers()[0].base_weight().data().as_ptr(),
        pipeline.cpu_model().expect("cpu").layers[0].self_attn.w_q.data().as_ptr(),
    ));

    // Transition to explicit CudaNf4Base (no empty Vec; Transformer is dropped).
    pipeline.transition_to_cuda_nf4_base(None);
    assert!(pipeline.is_cuda_nf4_base());
    assert!(matches!(pipeline.base_storage(), BaseWeightStorage::CudaNf4Base { .. }));
    assert!(matches!(pipeline.cpu_model(), Err(Error::UnsupportedOperation(_))));
    assert!(matches!(pipeline.cpu_model_mut(), Err(Error::UnsupportedOperation(_))));
    assert!(matches!(
        pipeline.generate("hello", &GenerateConfig::greedy(4)),
        Err(Error::UnsupportedOperation(_))
    ));
    assert!(matches!(pipeline.merge_lora_to_cpu(), Err(Error::UnsupportedOperation(_))));

    for lora in pipeline.lora_layers() {
        assert!(!lora.has_base_weight());
        assert!(!lora.lora_a().is_empty());
        assert!(!lora.lora_b().is_empty());
    }

    // Adapter-only checkpoint save remains 100% independent of base weights.
    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = tmp.path().join("ckpt");
    let sample = InstructSample {
        instruction: "hi".into(),
        response: "hello".into(),
        system: None,
        metadata: None,
    };
    let mut trainer = InstructTrainer::with_heldout(
        pipeline,
        vec![sample.clone()],
        vec![sample],
        InstructTrainingConfig {
            checkpoint_dir: ckpt_dir.clone(),
            ..InstructTrainingConfig::default()
        },
    )
    .expect("trainer");
    let metrics = InstructEpochMetrics {
        epoch: 0,
        train_loss: 1.5,
        val_loss: 1.4,
        train_perplexity: 1.5_f32.exp(),
        val_perplexity: 1.4_f32.exp(),
        learning_rate: 1e-4,
        epoch_time_ms: 10,
        samples_per_sec: 1.0,
    };
    trainer.save_checkpoint(&ckpt_dir, 0, &metrics).expect("save_checkpoint");
    let st_bytes = std::fs::read(ckpt_dir.join("model.safetensors")).expect("read safetensors");
    let st = safetensors::SafeTensors::deserialize(&st_bytes).expect("parse safetensors");
    assert_eq!(st.len(), cfg.num_hidden_layers * LoraModule::ALL.len() * 2);
}

#[test]
fn classify_pipeline_cuda_nf4_base_preserves_classifier_and_refuses_cpu_model() {
    let cfg = tiny_config();
    let mut cpipe = ClassifyPipeline::new(
        &cfg,
        ClassifyConfig {
            num_classes: 3,
            lora_rank: 4,
            lora_alpha: 8.0,
            ..ClassifyConfig::default()
        },
    );
    assert!(!cpipe.is_cuda_nf4_base());
    let head_params_before = cpipe.classifier.num_parameters();

    cpipe.transition_to_cuda_nf4_base(None);
    assert!(cpipe.is_cuda_nf4_base());
    assert!(matches!(cpipe.cpu_model(), Err(Error::UnsupportedOperation(_))));
    assert_eq!(cpipe.classifier.num_parameters(), head_params_before);
    assert_eq!(cpipe.model_config().num_hidden_layers, cfg.num_hidden_layers);
}

#[test]
fn honest_7b_cpu_fallback_fails_fast_under_48g_memory_max() {
    // Qwen2.5-Coder-7B dimensions: 28 layers, hidden=3584, inter=18944, vocab=152064.
    let qwen_7b = TransformerConfig {
        hidden_size: 3584,
        num_attention_heads: 28,
        num_kv_heads: 4,
        intermediate_size: 18944,
        num_hidden_layers: 28,
        vocab_size: 152_064,
        max_position_embeddings: 32_768,
        rms_norm_eps: 1e-6,
        use_bias: true,
        ..TransformerConfig::qwen2_0_5b()
    };
    let limit_48g: u64 = 48 * 1024 * 1024 * 1024;
    let est = estimate_cpu_fp32_host_bytes(&qwen_7b);
    assert!(est > limit_48g * 9 / 10, "7B FP32 estimate ({est}) must exceed 90% of 48 GiB");

    let err = check_cpu_fp32_memory_budget_with_limit(&qwen_7b, limit_48g)
        .expect_err("7B CPU FP32 fallback must fail fast under 48 GiB MemoryMax");
    let msg = err.to_string();
    assert!(msg.contains("48.0 GiB"), "diagnostic must state limit, got: {msg}");
    assert!(msg.contains("--quantize-nf4"), "diagnostic must recommend NF4, got: {msg}");

    // Tiny model easily passes 48 GiB budget.
    check_cpu_fp32_memory_budget_with_limit(&tiny_config(), limit_48g)
        .expect("tiny model must fit within 48 GiB");
}

#[test]
#[should_panic(expected = "base_weight is absent")]
fn lora_adapter_only_forward_panics_loudly() {
    let lora = LoRALayer::new_adapter_only(4, 4, 2, 4.0);
    assert!(!lora.has_base_weight());
    let x = Tensor::zeros(4, false);
    let _ = lora.forward(&x);
}
