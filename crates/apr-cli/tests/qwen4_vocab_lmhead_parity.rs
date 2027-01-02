//! GH-8638 G6: Vocab / `lm_head` alignment and fail-closed validation across
//! import -> finetune -> merge -> serve for `qwen4_exp` and padded `lm_head` models.
#![cfg(all(feature = "inference", feature = "training"))]

use aprender::format::converter::{apr_import, ImportOptions};
use aprender::format::v2::{AprV2Metadata, AprV2Writer};
use entrenar::cli::run_command;
use entrenar::config::{Cli, Command, MergeArgs, MergeMethod};
use entrenar::finetune::{InstructConfig, InstructPipeline};
use entrenar::transformer::qwen4_fixture::qwen4_fixture_config;
use realizar::apr_transformer::AprTransformer;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use std::fs;
use std::path::Path;
use std::process::Command as StdCommand;
use tempfile::tempdir;

fn make_vocab_strings(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("tok_{i}")).collect()
}

fn write_hf_tokenizer_json(path: &Path, count: usize) {
    let entries: Vec<String> = (0..count).map(|i| format!("\"tok_{i}\": {i}")).collect();
    let json = format!(
        r#"{{
  "version": "1.0",
  "model": {{
    "type": "BPE",
    "vocab": {{{}}},
    "merges": ["tok_0 tok_1"]
  }}
}}"#,
        entries.join(", ")
    );
    fs::write(path, json).expect("write tokenizer.json");
}

fn f32_bytes(len: usize, base: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let v = base + ((i % 17) as f32) * 0.002;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(len: usize, val: f32) -> Vec<u8> {
    let bits = (val.to_bits() >> 16) as u16;
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn write_safetensors_base(
    path: &Path,
    embed_vocab: usize,
    lm_head_vocab: usize,
    hidden: usize,
    dtype: Dtype,
) {
    let kv_dim = hidden / 2;
    let inter = hidden * 2;
    let specs: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![embed_vocab, hidden],
            if dtype == Dtype::BF16 {
                bf16_bytes(embed_vocab * hidden, 0.02)
            } else {
                f32_bytes(embed_vocab * hidden, 0.02)
            },
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![hidden],
            f32_bytes(hidden, 1.0),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![hidden, hidden],
            f32_bytes(hidden * hidden, 0.01),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![kv_dim, hidden],
            f32_bytes(kv_dim * hidden, 0.01),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![kv_dim, hidden],
            f32_bytes(kv_dim * hidden, 0.01),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![hidden, hidden],
            f32_bytes(hidden * hidden, 0.01),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![hidden],
            f32_bytes(hidden, 1.0),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![inter, hidden],
            f32_bytes(inter * hidden, 0.01),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![inter, hidden],
            f32_bytes(inter * hidden, 0.01),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![hidden, inter],
            f32_bytes(hidden * inter, 0.01),
        ),
        (
            "model.norm.weight".into(),
            vec![hidden],
            f32_bytes(hidden, 1.0),
        ),
        (
            "lm_head.weight".into(),
            vec![lm_head_vocab, hidden],
            if dtype == Dtype::BF16 {
                bf16_bytes(lm_head_vocab * hidden, 0.03)
            } else {
                f32_bytes(lm_head_vocab * hidden, 0.03)
            },
        ),
    ];

    let views: Vec<(&str, TensorView<'_>)> = specs
        .iter()
        .map(|(name, shape, bytes)| {
            let dt = if (name == "lm_head.weight" || name == "model.embed_tokens.weight")
                && dtype == Dtype::BF16
            {
                Dtype::BF16
            } else {
                Dtype::F32
            };
            (
                name.as_str(),
                TensorView::new(dt, shape.clone(), bytes).expect("tensor view"),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, &None, path).expect("write safetensors");
}

fn write_peft_adapter(dir: &Path, hidden: usize) {
    fs::create_dir_all(dir).expect("mkdir adapter");
    let cfg = r#"{"peft_type":"LORA","r":4,"lora_alpha":16.0}"#;
    fs::write(dir.join("adapter_config.json"), cfg).expect("write adapter_config.json");
    let pfx = "base_model.model.model.layers.0.self_attn";
    let a = f32_bytes(4 * hidden, 0.05);
    let b = f32_bytes(hidden * 4, 0.05);
    let views = vec![
        (
            format!("{pfx}.q_proj.lora_A.weight"),
            TensorView::new(Dtype::F32, vec![4, hidden], &a).expect("a"),
        ),
        (
            format!("{pfx}.q_proj.lora_B.weight"),
            TensorView::new(Dtype::F32, vec![hidden, 4], &b).expect("b"),
        ),
    ];
    safetensors::serialize_to_file(views, &None, &dir.join("adapter_model.safetensors"))
        .expect("write adapter safetensors");
}

#[test]
fn import_preserves_padded_lm_head_and_rejects_vocab_or_shape_mismatch() {
    let dir = tempdir().expect("tempdir");
    let hidden = 16;
    let lm_vocab = 32;

    // 1. Happy path: padded lm_head (32) >= tokenizer (24) preserves 32 rows into serve.
    let valid_dir = dir.path().join("valid");
    fs::create_dir_all(&valid_dir).expect("mkdir valid");
    let cfg = format!(
        r#"{{
  "model_type": "llama",
  "architectures": ["LlamaForCausalLM"],
  "hidden_size": {hidden},
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "intermediate_size": 32,
  "vocab_size": {lm_vocab},
  "tie_word_embeddings": false
}}"#
    );
    fs::write(valid_dir.join("config.json"), &cfg).expect("write config.json");
    write_hf_tokenizer_json(&valid_dir.join("tokenizer.json"), 24);
    let st_valid = valid_dir.join("model.safetensors");
    write_safetensors_base(&st_valid, lm_vocab, lm_vocab, hidden, Dtype::F32);
    let apr_valid = valid_dir.join("model.apr");
    apr_import(
        st_valid.to_str().expect("utf8"),
        &apr_valid,
        ImportOptions::default(),
    )
    .expect("padded import must succeed");

    let served = AprTransformer::from_apr_file(&apr_valid).expect("serve imported apr");
    assert_eq!(served.config.vocab_size, lm_vocab);
    assert_eq!(served.lm_head_f32().len(), lm_vocab * hidden);
    let logits = served.forward(&[1, 2, 3]).expect("forward");
    assert_eq!(logits.len(), lm_vocab);
    assert!(logits.iter().all(|v| v.is_finite()));

    // 2. Fail closed even when strict=false if tokenizer vocab (40) > lm_head_vocab (32).
    let oob_dir = dir.path().join("oob_tok");
    fs::create_dir_all(&oob_dir).expect("mkdir oob");
    fs::write(oob_dir.join("config.json"), &cfg).expect("write config.json");
    write_hf_tokenizer_json(&oob_dir.join("tokenizer.json"), 40);
    let st_oob = oob_dir.join("model.safetensors");
    write_safetensors_base(&st_oob, lm_vocab, lm_vocab, hidden, Dtype::F32);
    let oob_res = apr_import(
        st_oob.to_str().expect("utf8"),
        oob_dir.join("out.apr"),
        ImportOptions::default(),
    );
    assert!(
        oob_res.is_err(),
        "import must fail closed when tokenizer vocab 40 > lm_head vocab 32"
    );

    // 3. Fail closed even when strict=false if lm_head.weight is truncated (16 vs 32).
    let trunc_dir = dir.path().join("trunc_head");
    fs::create_dir_all(&trunc_dir).expect("mkdir trunc");
    fs::write(trunc_dir.join("config.json"), &cfg).expect("write config.json");
    write_hf_tokenizer_json(&trunc_dir.join("tokenizer.json"), 12);
    let st_trunc = trunc_dir.join("model.safetensors");
    write_safetensors_base(&st_trunc, lm_vocab, 16, hidden, Dtype::F32);
    let trunc_res = apr_import(
        st_trunc.to_str().expect("utf8"),
        trunc_dir.join("out.apr"),
        ImportOptions::default(),
    );
    assert!(
        trunc_res.is_err(),
        "import must fail closed when lm_head.weight is truncated"
    );
}

fn write_qwen4_apr(path: &Path, num_layers: usize, vocab: usize, hidden: usize, tok_len: usize) {
    let cfg = qwen4_fixture_config();
    let kv_dim = cfg.num_kv_heads * (hidden / cfg.num_attention_heads);
    let inter = cfg.intermediate_size;
    let mut md = AprV2Metadata::new("qwen4_exp");
    md.architecture = Some("qwen2".into());
    md.hf_architecture = cfg.hf_architecture.clone();
    md.hf_model_type = cfg.hf_model_type.clone();
    md.hidden_size = Some(hidden);
    md.num_layers = Some(num_layers);
    md.num_heads = Some(cfg.num_attention_heads);
    md.num_kv_heads = Some(cfg.num_kv_heads);
    md.intermediate_size = Some(inter);
    md.vocab_size = Some(vocab);
    md.max_position_embeddings = Some(cfg.max_position_embeddings);
    md.rope_theta = Some(cfg.rope_theta);
    md.rms_norm_eps = Some(cfg.rms_norm_eps);
    md.custom.insert(
        "tokenizer.vocabulary".into(),
        serde_json::to_value(make_vocab_strings(tok_len)).expect("vocab json"),
    );
    md.custom.insert(
        "tokenizer.merges".into(),
        serde_json::to_value(vec!["tok_0 tok_1"]).expect("merges json"),
    );

    let mut w = AprV2Writer::new(md);
    let f32s = |n: usize, base: f32| -> Vec<f32> {
        (0..n).map(|i| base + ((i % 17) as f32) * 0.002).collect()
    };
    w.add_f32_tensor(
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        &f32s(vocab * hidden, 0.02),
    );
    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        w.add_f32_tensor(
            &format!("{p}.input_layernorm.weight"),
            vec![hidden],
            &f32s(hidden, 1.0),
        );
        w.add_f32_tensor(
            &format!("{p}.self_attn.q_proj.weight"),
            vec![hidden, hidden],
            &f32s(hidden * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            &f32s(kv_dim * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            &f32s(kv_dim * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.self_attn.o_proj.weight"),
            vec![hidden, hidden],
            &f32s(hidden * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            &f32s(hidden, 1.0),
        );
        w.add_f32_tensor(
            &format!("{p}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            &f32s(inter * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.mlp.up_proj.weight"),
            vec![inter, hidden],
            &f32s(inter * hidden, 0.01),
        );
        w.add_f32_tensor(
            &format!("{p}.mlp.down_proj.weight"),
            vec![hidden, inter],
            &f32s(hidden * inter, 0.01),
        );
    }
    w.add_f32_tensor("model.norm.weight", vec![hidden], &f32s(hidden, 1.0));
    w.add_f32_tensor(
        "lm_head.weight",
        vec![vocab, hidden],
        &f32s(vocab * hidden, 0.03),
    );
    w.write_to(&mut fs::File::create(path).expect("create apr"))
        .expect("write apr");
}

#[test]
fn qwen4_finetune_merge_serve_preserves_padded_lm_head_and_fails_closed() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = qwen4_fixture_config();
    cfg.tie_word_embeddings = false;
    let vocab = cfg.vocab_size; // 256
    let hidden = cfg.hidden_size; // 64
    let tok_len = 200; // padded lm_head: 256 >= 200

    // Stage A: build qwen4_exp APR with padded lm_head and 200-token vocab -> InstructPipeline::from_apr
    let q4_apr = dir.path().join("qwen4_padded.apr");
    write_qwen4_apr(&q4_apr, cfg.num_hidden_layers, vocab, hidden, tok_len);

    let pipeline = InstructPipeline::from_apr(&q4_apr, &cfg, InstructConfig::default())
        .expect("qwen4_exp InstructPipeline::from_apr must preserve padded lm_head");
    assert_eq!(pipeline.model_config().vocab_size, vocab);

    // Stage B: LoRA adapter merge preserves BF16 padded lm_head.weight & fails closed on truncation/OOB.
    let merge_dir = dir.path().join("st_merge");
    fs::create_dir_all(&merge_dir).expect("mkdir merge_dir");
    let st_base = merge_dir.join("model.safetensors");
    write_safetensors_base(&st_base, vocab, vocab, hidden, Dtype::BF16);
    write_hf_tokenizer_json(&merge_dir.join("tokenizer.json"), tok_len);
    let adapter_dir = dir.path().join("adapter");
    write_peft_adapter(&adapter_dir, hidden);

    let merged_st = dir.path().join("merged.safetensors");
    run_command(Cli {
        verbose: false,
        quiet: true,
        command: Command::Merge(MergeArgs {
            models: vec![],
            output: merged_st.clone(),
            method: MergeMethod::LoraAdapter,
            weight: None,
            density: None,
            weights: None,
            base: Some(st_base),
            adapter: Some(adapter_dir.clone()),
        }),
    })
    .expect("lora-adapter merge with BF16 padded lm_head must succeed");

    let merged_bytes = fs::read(&merged_st).expect("read merged safetensors");
    let parsed = SafeTensors::deserialize(&merged_bytes).expect("parse merged safetensors");
    let lm_view = parsed
        .tensor("lm_head.weight")
        .expect("BF16 padded lm_head.weight must NOT be dropped during merge");
    assert_eq!(lm_view.shape(), &[vocab, hidden]);
    assert_eq!(lm_view.dtype(), Dtype::BF16);

    // Merge must fail closed on truncated lm_head.weight (128 vs 256).
    let trunc_dir = dir.path().join("st_trunc");
    fs::create_dir_all(&trunc_dir).expect("mkdir trunc_dir");
    let st_trunc = trunc_dir.join("model.safetensors");
    write_safetensors_base(&st_trunc, vocab, 128, hidden, Dtype::F32);
    let trunc_merge = run_command(Cli {
        verbose: false,
        quiet: true,
        command: Command::Merge(MergeArgs {
            models: vec![],
            output: dir.path().join("bad_trunc.safetensors"),
            method: MergeMethod::LoraAdapter,
            weight: None,
            density: None,
            weights: None,
            base: Some(st_trunc),
            adapter: Some(adapter_dir.clone()),
        }),
    });
    assert!(
        trunc_merge.is_err(),
        "merge must fail closed when lm_head.weight shape != embed_tokens.weight shape"
    );

    // Merge must fail closed when sibling tokenizer.json vocab (300) > lm_head_vocab (256).
    let oob_merge_dir = dir.path().join("st_oob_tok");
    fs::create_dir_all(&oob_merge_dir).expect("mkdir oob_merge_dir");
    let st_oob_tok = oob_merge_dir.join("model.safetensors");
    write_safetensors_base(&st_oob_tok, vocab, vocab, hidden, Dtype::F32);
    write_hf_tokenizer_json(&oob_merge_dir.join("tokenizer.json"), 300);
    let oob_merge = run_command(Cli {
        verbose: false,
        quiet: true,
        command: Command::Merge(MergeArgs {
            models: vec![],
            output: dir.path().join("bad_oob.safetensors"),
            method: MergeMethod::LoraAdapter,
            weight: None,
            density: None,
            weights: None,
            base: Some(st_oob_tok),
            adapter: Some(adapter_dir.clone()),
        }),
    });
    assert!(
        oob_merge.is_err(),
        "merge must fail closed when sibling tokenizer vocab 300 > lm_head vocab 256"
    );

    // Stage C: `apr finetune --merge` + `AprTransformer::from_apr_file` serve preserves 256-logit shape.
    let q4_1l_apr = dir.path().join("q4_1l.apr");
    let merged_apr = dir.path().join("q4_1l_merged.apr");
    write_qwen4_apr(&q4_1l_apr, 1, vocab, hidden, tok_len);

    let mut cmd = StdCommand::new(env!("CARGO_BIN_EXE_apr"));
    cmd.arg("finetune")
        .arg(&q4_1l_apr)
        .arg("--merge")
        .arg("--adapter")
        .arg(&adapter_dir)
        .arg("-o")
        .arg(&merged_apr);
    assert!(cmd.status().expect("run apr finetune --merge").success());

    let served_q4 = AprTransformer::from_apr_file(&merged_apr).expect("serve merged qwen4 apr");
    assert_eq!(served_q4.config.vocab_size, vocab);
    assert_eq!(served_q4.lm_head_f32().len(), vocab * hidden);
    let q4_logits = served_q4.forward(&[1, 2, 3]).expect("forward q4");
    assert_eq!(q4_logits.len(), vocab);
    assert!(q4_logits.iter().all(|v| v.is_finite()));
}
