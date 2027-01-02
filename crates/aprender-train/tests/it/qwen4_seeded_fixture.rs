//! Integration tests for #8638 G8a: small seeded Qwen4 (`qwen4_exp`) fixture model
//! fitting the Jetson memory budget and multi-step fine-tuning with falling eval loss.

use entrenar::finetune::instruct_corpus::InstructChatTemplate;
use entrenar::finetune::instruct_pipeline::{InstructConfig, InstructPipeline};
use entrenar::lora::qwen4_adapter_size;
use entrenar::transformer::{
    build_seeded_qwen4_pipeline, build_seeded_qwen4_transformer, qwen4_fixture_config,
    qwen4_fixture_spec, qwen4_fixture_vram_budget_bytes, qwen4_fixture_weight_checksum,
    QWEN4_FIXTURE_DEFAULT_SEED,
};

#[test]
fn qwen4_seeded_fixture_is_deterministic_and_fits_jetson() {
    let cfg = qwen4_fixture_config();
    assert_eq!(cfg.hf_model_type.as_deref(), Some("qwen4_exp"));
    assert_eq!(cfg.hf_architecture.as_deref(), Some("Qwen4ExpForConditionalGeneration"));
    assert!(!cfg.use_bias, "qwen4_exp uses attention_bias=false");
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.num_hidden_layers, 4);
    assert_eq!(cfg.hidden_size, 64);
    assert_eq!(cfg.vocab_size, 256);
    assert_eq!(
        InstructChatTemplate::from_model_metadata(
            cfg.hf_model_type.as_deref(),
            cfg.hf_architecture.as_deref(),
        ),
        InstructChatTemplate::Qwen4Exp
    );

    // Every NF4-quantizable projection matrix must align to NF4_BLOCK_SIZE (64).
    let h = cfg.hidden_size;
    let q = cfg.q_dim();
    let kv = cfg.num_kv_heads * cfg.head_dim();
    let inter = cfg.intermediate_size;
    for elems in [q * h, kv * h, h * q, inter * h, h * inter] {
        assert_eq!(elems % 64, 0, "weight elements {elems} must divide cleanly by 64");
    }

    // Jetson runner budget: fixture training footprint at seq_len=64 stays well under 16 MiB.
    let vram_bytes = qwen4_fixture_vram_budget_bytes(64);
    assert!(vram_bytes > 0 && vram_bytes < 16 * 1024 * 1024, "vram_bytes={vram_bytes}");

    // Adapter size under Qwen4 attention+shared_expert preset touches zero router/routed params.
    let spec = qwen4_fixture_spec();
    let adapter = qwen4_adapter_size(&spec, 8, 2).expect("qwen4 fixture adapter size");
    assert!(adapter.trainable_params > 0);
    assert_eq!((adapter.router_params_touched, adapter.routed_expert_params_touched), (0, 0));

    // Seed determinism: identical seeds match bit-for-bit; different seeds diverge.
    let m1 = build_seeded_qwen4_transformer(QWEN4_FIXTURE_DEFAULT_SEED);
    let m2 = build_seeded_qwen4_transformer(QWEN4_FIXTURE_DEFAULT_SEED);
    let m3 = build_seeded_qwen4_transformer(QWEN4_FIXTURE_DEFAULT_SEED + 1);
    let c1 = qwen4_fixture_weight_checksum(&m1);
    let c2 = qwen4_fixture_weight_checksum(&m2);
    let c3 = qwen4_fixture_weight_checksum(&m3);
    assert_eq!(c1, c2, "identical seed must yield identical fixture weights");
    assert_ne!(c1, c3, "distinct seed must yield distinct fixture weights");
}

fn fixture_dataset() -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let train_prompts =
        vec![vec![1, 2, 3, 4, 5, 6], vec![1, 2, 3, 7, 8, 9], vec![1, 2, 10, 11, 12, 13]];
    let train_responses =
        vec![vec![20, 21, 22, 23, 24], vec![20, 21, 25, 26, 27], vec![20, 21, 22, 28, 29]];
    let eval_prompts = vec![vec![1, 2, 3, 4, 5, 6], vec![1, 2, 10, 11, 12, 13]];
    let eval_responses = vec![vec![20, 21, 22, 23, 24], vec![20, 21, 22, 28, 29]];
    (train_prompts, train_responses, eval_prompts, eval_responses)
}

fn assert_finetune_eval_loss_falls(pipeline: &mut InstructPipeline, label: &str) {
    let (train_p, train_r, eval_p, eval_r) = fixture_dataset();
    let base_before: Vec<f32> =
        pipeline.cpu_model().expect("cpu model").layers[0].self_attn.w_q.data().to_vec();
    let lora_b_before: Vec<f32> = pipeline.lora_layers()[0].lora_b().data().to_vec();

    if !pipeline.is_cuda() {
        let ids: Vec<u32> = train_p[0].iter().chain(train_r[0].iter()).copied().collect();
        let logits = pipeline
            .cpu_model()
            .expect("cpu model")
            .forward_with_lora(&ids, pipeline.lora_layers());
        logits.set_grad(ndarray::Array1::from(vec![1.0_f32; logits.len()]));
        if let Some(op) = logits.backward_op() {
            op.backward();
        }
        for (idx, lora) in pipeline.lora_layers().iter().enumerate() {
            let g = lora.lora_b().grad().expect("LoRA B must receive gradient");
            let max_g = g.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            assert!(
                max_g.is_finite() && max_g > 0.0 && max_g < 1e4,
                "[{label}] LoRA B[{idx}] gradient out of range: max_g={max_g}"
            );
            lora.lora_a().zero_grad();
            lora.lora_b().zero_grad();
        }
    }

    let eval_before = pipeline.evaluate(&eval_p, &eval_r);
    assert!(eval_before.avg_loss.is_finite() && eval_before.avg_loss > 0.0);

    let mut first_train_loss = None;
    let mut last_train_loss = f32::NAN;
    for _epoch in 0..8 {
        for (p, r) in train_p.iter().zip(train_r.iter()) {
            let step = pipeline.train_step(p, r).expect("train_step");
            assert!(step.loss.is_finite() && step.loss > 0.0);
            if first_train_loss.is_none() {
                first_train_loss = Some(step.loss);
            }
            last_train_loss = step.loss;
        }
    }
    let first_train_loss = first_train_loss.expect("at least one step");
    let eval_after = pipeline.evaluate(&eval_p, &eval_r);
    pipeline.sync_lora_to_cpu();
    let lora_b_after: Vec<f32> = pipeline.lora_layers()[0].lora_b().data().to_vec();
    let lora_delta =
        lora_b_before.iter().zip(&lora_b_after).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let last_b_after: Vec<f32> =
        pipeline.lora_layers().last().expect("lora layer").lora_b().data().to_vec();
    let last_b_max = last_b_after.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    eprintln!(
        "[{label}] train_loss: {first_train_loss:.6} -> {last_train_loss:.6} | \
         eval_loss: {:.6} -> {:.6} | lora_delta={lora_delta:.6} last_b_max={last_b_max:.6}",
        eval_before.avg_loss, eval_after.avg_loss
    );

    assert!(eval_after.avg_loss.is_finite() && eval_after.avg_loss > 0.0);
    assert!(
        eval_after.avg_loss < eval_before.avg_loss - 1e-2,
        "[{label}] expected eval loss to fall: before={:.6}, after={:.6}",
        eval_before.avg_loss,
        eval_after.avg_loss
    );
    assert!(
        last_train_loss < first_train_loss - 1e-2,
        "[{label}] expected train loss to fall: before={first_train_loss:.6}, after={last_train_loss:.6}"
    );
    assert!(lora_delta > 1e-5, "[{label}] LoRA B did not update (delta={lora_delta})");

    let base_after: Vec<f32> =
        pipeline.cpu_model().expect("cpu model").layers[0].self_attn.w_q.data().to_vec();
    assert_eq!(base_before, base_after, "[{label}] base weights must remain frozen");
}

#[test]
fn qwen4_seeded_fixture_cpu_finetune_eval_loss_falls() {
    let instruct_cfg = InstructConfig {
        lora_rank: 8,
        lora_alpha: 16.0,
        learning_rate: 1e-2,
        max_seq_len: 32,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: false,
        ..InstructConfig::default()
    };
    let mut pipeline = build_seeded_qwen4_pipeline(QWEN4_FIXTURE_DEFAULT_SEED, instruct_cfg)
        .expect("cpu pipeline");
    assert_finetune_eval_loss_falls(&mut pipeline, "CPU");
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_seeded_fixture_cuda_qlora_eval_loss_falls() {
    let instruct_cfg = InstructConfig {
        lora_rank: 8,
        lora_alpha: 16.0,
        learning_rate: 1e-2,
        max_seq_len: 32,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: true,
        ..InstructConfig::default()
    };
    let mut pipeline = build_seeded_qwen4_pipeline(QWEN4_FIXTURE_DEFAULT_SEED, instruct_cfg)
        .expect("cuda pipeline");
    assert!(pipeline.is_cuda(), "CUDA NF4 must initialize for qwen4_fixture on RTX 4090");
    assert_finetune_eval_loss_falls(&mut pipeline, "CUDA-NF4");
}
