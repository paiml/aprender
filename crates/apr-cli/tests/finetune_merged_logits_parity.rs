//! End-to-end #8635 D4 parity test:
//! `InstructPipeline::from_apr` -> `InstructTrainer::train` (non-unit `alpha/rank`,
//! non-zero `lora_dropout`) -> `best/{model.safetensors, metadata.json}` ->
//! `apr finetune --merge --adapter <dir>` -> `AprTransformer::from_apr_file`.
//! Verifies full-position logit parity, per-token logprob parity, and non-vacuous
//! adapter effect across distinct eval prompts, plus D3 folder precedence.
#![cfg(all(feature = "inference", feature = "training"))]

use aprender::format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use aprender::format::AprV2DequantExt;
use entrenar::finetune::{
    InstructConfig, InstructPipeline, InstructSample, InstructTrainer, InstructTrainingConfig,
};
use entrenar::transformer::{ModelArchitecture, TransformerConfig};
use realizar::apr_transformer::AprTransformer;
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

const HIDDEN: usize = 16;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const KV_DIM: usize = 8;
const INTER: usize = 32;
const VOCAB: usize = 32;
const LAYERS: usize = 2;
const ROPE_THETA: f32 = 1_000_000.0;
const RMS_EPS: f32 = 1e-6;

fn synth(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + 7) as f32 * 0.23).sin() * scale + bias)
        .collect()
}

fn write_qwen2_base_apr(path: &Path) {
    let mut md = AprV2Metadata::new("d4-e2e-qwen2");
    md.architecture = Some("qwen2".into());
    md.hidden_size = Some(HIDDEN);
    md.vocab_size = Some(VOCAB);
    md.num_layers = Some(LAYERS);
    md.num_heads = Some(HEADS);
    md.num_kv_heads = Some(KV_HEADS);
    md.intermediate_size = Some(INTER);
    md.max_position_embeddings = Some(128);
    md.rope_theta = Some(ROPE_THETA);
    md.rms_norm_eps = Some(RMS_EPS);

    let mut vocab: Vec<String> = (b'a'..=b'z').map(|c| (c as char).to_string()).collect();
    vocab.extend([
        "<|im_start|>".to_string(),
        "<|im_end|>".to_string(),
        "<|endoftext|>".to_string(),
        "Ċ".to_string(),
        "Ġ".to_string(),
        "ab".to_string(),
    ]);
    assert_eq!(vocab.len(), VOCAB);
    md.custom.insert(
        "tokenizer.vocabulary".into(),
        serde_json::to_value(&vocab).expect("vocab value"),
    );
    md.custom.insert(
        "tokenizer.merges".into(),
        serde_json::Value::from(vec!["a b"]),
    );
    md.custom
        .insert("tokenizer.bos_token_id".into(), serde_json::Value::from(0));
    md.custom
        .insert("tokenizer.eos_token_id".into(), serde_json::Value::from(1));

    let mut w = AprV2Writer::new(md);
    w.add_f32_tensor(
        "model.embed_tokens.weight",
        vec![VOCAB, HIDDEN],
        &synth(VOCAB * HIDDEN, 3, 0.35, 0.0),
    );
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let s = l * 41;
        let specs: [(&str, Vec<usize>, usize, f32, f32); 12] = [
            ("input_layernorm.weight", vec![HIDDEN], s + 5, 0.2, 1.0),
            (
                "self_attn.q_proj.weight",
                vec![HIDDEN, HIDDEN],
                s + 7,
                0.3,
                0.0,
            ),
            ("self_attn.q_proj.bias", vec![HIDDEN], s + 9, 0.05, 0.01),
            (
                "self_attn.k_proj.weight",
                vec![KV_DIM, HIDDEN],
                s + 11,
                0.3,
                0.0,
            ),
            ("self_attn.k_proj.bias", vec![KV_DIM], s + 12, 0.05, -0.01),
            (
                "self_attn.v_proj.weight",
                vec![KV_DIM, HIDDEN],
                s + 13,
                0.3,
                0.0,
            ),
            ("self_attn.v_proj.bias", vec![KV_DIM], s + 14, 0.05, 0.02),
            (
                "self_attn.o_proj.weight",
                vec![HIDDEN, HIDDEN],
                s + 17,
                0.3,
                0.0,
            ),
            (
                "post_attention_layernorm.weight",
                vec![HIDDEN],
                s + 19,
                0.2,
                1.0,
            ),
            (
                "mlp.gate_proj.weight",
                vec![INTER, HIDDEN],
                s + 23,
                0.25,
                0.0,
            ),
            ("mlp.up_proj.weight", vec![INTER, HIDDEN], s + 29, 0.25, 0.0),
            (
                "mlp.down_proj.weight",
                vec![HIDDEN, INTER],
                s + 31,
                0.25,
                0.0,
            ),
        ];
        for (suffix, shape, seed, sc, bias) in specs {
            let n: usize = shape.iter().product();
            w.add_f32_tensor(format!("{p}.{suffix}"), shape, &synth(n, seed, sc, bias));
        }
    }
    w.add_f32_tensor(
        "model.norm.weight",
        vec![HIDDEN],
        &synth(HIDDEN, 37, 0.2, 1.0),
    );
    w.add_f32_tensor(
        "lm_head.weight",
        vec![VOCAB, HIDDEN],
        &synth(VOCAB * HIDDEN, 41, 0.35, 0.0),
    );
    fs::write(path, w.write().expect("serialize base apr")).expect("write base apr");
}

fn qwen2_config() -> TransformerConfig {
    TransformerConfig {
        hidden_size: HIDDEN,
        num_attention_heads: HEADS,
        num_kv_heads: KV_HEADS,
        intermediate_size: INTER,
        num_hidden_layers: LAYERS,
        vocab_size: VOCAB,
        max_position_embeddings: 128,
        rms_norm_eps: RMS_EPS,
        rope_theta: ROPE_THETA,
        use_bias: true,
        head_dim_override: None,
        architecture: ModelArchitecture::Decoder,
        hf_architecture: Some("Qwen2ForCausalLM".into()),
        hf_model_type: Some("qwen2".into()),
        tie_word_embeddings: false,
    }
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "slice length mismatch");
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

fn prompt_logprobs(logits: &[f32], prompt: &[u32]) -> Vec<f32> {
    assert_eq!(logits.len(), prompt.len() * VOCAB);
    (1..prompt.len())
        .map(|t| {
            let row = &logits[(t - 1) * VOCAB..t * VOCAB];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_v + row.iter().map(|&x| (x - max_v).exp()).sum::<f32>().ln();
            row[prompt[t] as usize] - lse
        })
        .collect()
}

fn run_apr_merge(base: &Path, adapter_dir: &Path, out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_apr"))
        .arg("finetune")
        .arg(base)
        .arg("--merge")
        .arg("--adapter")
        .arg(adapter_dir)
        .arg("-o")
        .arg(out)
        .output()
        .expect("spawn apr finetune --merge")
}

fn serve_all_positions(model: &AprTransformer, prompt: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(prompt.len() * VOCAB);
    for end in 1..=prompt.len() {
        out.extend(
            model
                .forward(&prompt[..end])
                .expect("AprTransformer forward"),
        );
    }
    out
}

fn verify_d3_folder_precedence(
    base_apr: &Path,
    best_dir: &Path,
    tmp_dir: &Path,
    merged_ref: &Path,
) {
    let ambig_dir = tmp_dir.join("ambig");
    fs::create_dir_all(&ambig_dir).expect("mkdir ambig");
    fs::copy(
        best_dir.join("model.safetensors"),
        ambig_dir.join("model.safetensors"),
    )
    .expect("copy");
    fs::write(ambig_dir.join("extra.apr"), b"not-known").expect("write extra.apr");
    let ambig_out = run_apr_merge(base_apr, &ambig_dir, &tmp_dir.join("nope.apr"));
    assert!(
        !ambig_out.status.success(),
        "unrecognised extra weight file must be refused"
    );

    // Known pair: adapter_model.safetensors must beat model.safetensors (leaving dummy unreadable).
    let both_dir = tmp_dir.join("both");
    fs::create_dir_all(&both_dir).expect("mkdir both");
    fs::copy(
        best_dir.join("model.safetensors"),
        both_dir.join("adapter_model.safetensors"),
    )
    .expect("copy adapter_model.safetensors");
    fs::copy(
        best_dir.join("metadata.json"),
        both_dir.join("metadata.json"),
    )
    .expect("copy meta");
    fs::write(both_dir.join("model.safetensors"), b"not-opened").expect("write fallback stub");
    let merged_both = tmp_dir.join("merged_both.apr");
    let both_out = run_apr_merge(base_apr, &both_dir, &merged_both);
    assert!(
        both_out.status.success(),
        "D3 precedence must select adapter_model.safetensors: {}",
        String::from_utf8_lossy(&both_out.stderr)
    );
    let both_bytes = fs::read(&merged_both).expect("read merged_both");
    let ref_bytes = fs::read(merged_ref).expect("read merged_ref");
    let both_reader = AprV2Reader::from_bytes(&both_bytes).expect("parse merged_both");
    let ref_reader = AprV2Reader::from_bytes(&ref_bytes).expect("parse merged_ref");
    let used_adapter = both_reader
        .metadata()
        .custom
        .get("merge_adapter")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    assert!(
        used_adapter.ends_with("adapter_model.safetensors"),
        "expected adapter_model.safetensors provenance, got {used_adapter}"
    );
    assert_eq!(both_reader.tensor_names(), ref_reader.tensor_names());
    for name in both_reader.tensor_names() {
        assert_eq!(
            both_reader.get_tensor_as_f32(name),
            ref_reader.get_tensor_as_f32(name),
            "merged tensor {name} must match across D3 precedence"
        );
    }
}

fn assert_eval_prompts_parity(
    pipe: &InstructPipeline,
    base_served: &AprTransformer,
    merged_served: &AprTransformer,
) {
    let eval_prompts: [&[u32]; 3] = [&[1, 5, 9, 3], &[2, 7, 4, 8, 6], &[10, 0, 15, 22, 3, 18]];
    let mut worst_logit_diff = 0.0f32;
    let mut worst_lp_diff = 0.0f32;
    for (idx, prompt) in eval_prompts.iter().enumerate() {
        let base_logits = serve_all_positions(base_served, prompt);
        let merged_logits = serve_all_positions(merged_served, prompt);
        let unmerged_tensor = pipe.model.forward_with_lora(prompt, pipe.lora_layers());
        let unmerged_logits = unmerged_tensor
            .data()
            .as_slice()
            .expect("contiguous")
            .to_vec();

        let adapter_effect = max_abs_diff(&unmerged_logits, &base_logits);
        let logit_diff = max_abs_diff(&merged_logits, &unmerged_logits);
        let base_lp = prompt_logprobs(&base_logits, prompt);
        let unmerged_lp = prompt_logprobs(&unmerged_logits, prompt);
        let merged_lp = prompt_logprobs(&merged_logits, prompt);
        let lp_effect = max_abs_diff(&unmerged_lp, &base_lp);
        let lp_diff = max_abs_diff(&merged_lp, &unmerged_lp);
        eprintln!(
            "prompt[{idx}] len={}: adapter_effect={adapter_effect:.6e}, lp_effect={lp_effect:.6e}, logit_diff={logit_diff:.6e}, lp_diff={lp_diff:.6e}",
            prompt.len()
        );
        assert!(
            adapter_effect > 1e-2,
            "prompt[{idx}] non-vacuous adapter shift: {adapter_effect}"
        );
        assert!(
            lp_effect > 1e-2,
            "prompt[{idx}] non-vacuous logprob shift: {lp_effect}"
        );
        for pos in 0..prompt.len() {
            let sl = pos * VOCAB..(pos + 1) * VOCAB;
            assert_eq!(
                argmax(&merged_logits[sl.clone()]),
                argmax(&unmerged_logits[sl])
            );
        }
        worst_logit_diff = worst_logit_diff.max(logit_diff);
        worst_lp_diff = worst_lp_diff.max(lp_diff);
    }

    // Measured worst-case across prompts above: logit_diff = 8.940697e-7, lp_diff = 7.152557e-7.
    // 1e-5 leaves ~11x float margin while catching any merge/scale/dropout/bias regression.
    const PARITY_TOLERANCE: f32 = 1e-5;
    assert!(
        worst_logit_diff <= PARITY_TOLERANCE,
        "logit max_abs_diff={worst_logit_diff:.6e}"
    );
    assert!(
        worst_lp_diff <= PARITY_TOLERANCE,
        "logprob max_abs_diff={worst_lp_diff:.6e}"
    );
}

#[test]
fn instruct_checkpoint_merge_matches_unmerged_lora_logits_and_logprobs() {
    let tmp = tempdir().expect("tempdir");
    let base_apr = tmp.path().join("base.apr");
    let ckpt_dir = tmp.path().join("checkpoints");
    let merged_apr = tmp.path().join("merged.apr");
    write_qwen2_base_apr(&base_apr);

    let instruct_cfg = InstructConfig {
        lora_rank: 4,
        lora_alpha: 12.0, // scale = 3.0 != 1.0
        learning_rate: 5e-2,
        epochs: 1,
        max_seq_len: 128,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: false,
        lora_dropout: 0.1,
        ..InstructConfig::default()
    };
    let pipeline =
        InstructPipeline::from_apr(&base_apr, &qwen2_config(), instruct_cfg).expect("from_apr");
    let train_corpus: Vec<InstructSample> = (0..6)
        .map(|i| InstructSample {
            instruction: format!("ab{}", (b'c' + i as u8) as char),
            response: format!("xyzw{}", (b'm' + i as u8) as char),
            system: None,
            metadata: None,
        })
        .collect();
    let val_corpus = vec![InstructSample {
        instruction: "abcd".into(),
        response: "efgh".into(),
        system: None,
        metadata: None,
    }];
    let tcfg = InstructTrainingConfig {
        epochs: 1,
        save_every: 1,
        checkpoint_dir: ckpt_dir.clone(),
        seed: 7,
        ..InstructTrainingConfig::default()
    };
    let mut trainer =
        InstructTrainer::with_heldout(pipeline, train_corpus, val_corpus, tcfg).expect("trainer");
    let result = trainer.train().expect("train");
    assert_eq!(result.best_epoch, 0);

    let best_dir = ckpt_dir.join("best");
    assert!(
        best_dir.join("model.safetensors").exists(),
        "best/model.safetensors written"
    );
    assert!(
        best_dir.join("metadata.json").exists(),
        "best/metadata.json written"
    );
    assert!(
        !best_dir.join("model.apr").exists(),
        "instruct checkpoint writes safetensors only"
    );

    let merge_out = run_apr_merge(&base_apr, &best_dir, &merged_apr);
    assert!(
        merge_out.status.success(),
        "apr finetune --merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    verify_d3_folder_precedence(&base_apr, &best_dir, tmp.path(), &merged_apr);

    let merged_bytes = fs::read(&merged_apr).expect("read merged.apr");
    let reader = AprV2Reader::from_bytes(&merged_bytes).expect("parse merged.apr");
    let names = reader.tensor_names();
    assert!(!names.is_empty(), "merged.apr must contain tensors");
    assert!(
        !names
            .iter()
            .any(|n| n.to_ascii_lowercase().contains("lora_")),
        "merged.apr must not contain residual LoRA tensors"
    );

    let base_served = AprTransformer::from_apr_file(&base_apr).expect("load base.apr");
    let merged_served = AprTransformer::from_apr_file(&merged_apr).expect("load merged.apr");
    assert_eval_prompts_parity(trainer.pipeline(), &base_served, &merged_served);
}

#[test]
fn instruct_all_linear_checkpoint_merge_matches_unmerged_lora_logits_and_logprobs() {
    use entrenar::finetune::instruct_pipeline::LoraModule;
    let tmp = tempdir().expect("tempdir");
    let base_apr = tmp.path().join("base.apr");
    let ckpt_dir = tmp.path().join("checkpoints");
    let merged_apr = tmp.path().join("merged.apr");
    write_qwen2_base_apr(&base_apr);

    let targets = LoraModule::parse_list(&["all-linear"]).expect("all-linear");
    assert_eq!(targets, LoraModule::ALL.to_vec());
    let instruct_cfg = InstructConfig {
        lora_rank: 4,
        lora_alpha: 12.0,
        learning_rate: 5e-2,
        epochs: 1,
        max_seq_len: 128,
        gradient_clip_norm: Some(1.0),
        quantize_nf4: false,
        lora_target_modules: targets,
        lora_dropout: 0.1,
    };
    let pipeline =
        InstructPipeline::from_apr(&base_apr, &qwen2_config(), instruct_cfg).expect("from_apr");
    assert_eq!(pipeline.lora_layers().len(), 7 * LAYERS);

    let train_corpus: Vec<InstructSample> = (0..6)
        .map(|i| InstructSample {
            instruction: format!("ab{}", (b'c' + i as u8) as char),
            response: format!("xyzw{}", (b'm' + i as u8) as char),
            system: None,
            metadata: None,
        })
        .collect();
    let val_corpus = vec![InstructSample {
        instruction: "abcd".into(),
        response: "efgh".into(),
        system: None,
        metadata: None,
    }];
    let tcfg = InstructTrainingConfig {
        epochs: 1,
        save_every: 1,
        checkpoint_dir: ckpt_dir.clone(),
        seed: 7,
        ..InstructTrainingConfig::default()
    };
    let mut trainer =
        InstructTrainer::with_heldout(pipeline, train_corpus, val_corpus, tcfg).expect("trainer");
    trainer.train().expect("train");

    let best_dir = ckpt_dir.join("best");
    let st_bytes = fs::read(best_dir.join("model.safetensors")).expect("read safetensors");
    let st = safetensors::SafeTensors::deserialize(&st_bytes).expect("parse safetensors");
    assert_eq!(st.len(), 2 * 7 * LAYERS);
    for layer in 0..LAYERS {
        for m in LoraModule::ALL {
            let b_name = format!("lora.{layer}.{}.lora_b", m.name());
            let view = st.tensor(&b_name).expect("b tensor present");
            let floats: &[f32] = bytemuck::cast_slice(view.data());
            let max_b = floats.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(
                max_b > 1e-6,
                "{b_name} stayed zero after all-linear training"
            );
        }
    }

    let merge_out = run_apr_merge(&base_apr, &best_dir, &merged_apr);
    assert!(
        merge_out.status.success(),
        "apr finetune --merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    let merged_bytes = fs::read(&merged_apr).expect("read merged.apr");
    let reader = AprV2Reader::from_bytes(&merged_bytes).expect("parse merged.apr");
    assert!(
        !reader
            .tensor_names()
            .iter()
            .any(|n| n.to_ascii_lowercase().contains("lora_")),
        "merged.apr must not contain residual LoRA tensors"
    );

    let base_served = AprTransformer::from_apr_file(&base_apr).expect("load base.apr");
    let merged_served = AprTransformer::from_apr_file(&merged_apr).expect("load merged.apr");
    assert_eval_prompts_parity(trainer.pipeline(), &base_served, &merged_served);
}
