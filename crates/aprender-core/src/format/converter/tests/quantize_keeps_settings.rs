use std::collections::BTreeMap;

use tempfile::TempDir;

use super::super::super::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
use super::super::super::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use super::super::{apr_convert, save_model_tensors_q4k, ConvertOptions, QuantizationType};
use crate::serialization::safetensors::save_safetensors;

const ARCH: &str = "llama";
const HIDDEN: usize = 512;
const HEADS: usize = 4;
const KV_HEADS: usize = 2; // 128-wide heads: 512/4 = 128, 2*128 = 256
const KV_DIM: usize = 256;
const INTERMEDIATE: usize = 256;
const VOCAB: usize = 32;
const CONTEXT: usize = 8192;
const ROPE_THETA: f32 = 500_000.0;
const RMS_EPS: f32 = 1e-5;

fn llama_tensors() -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let mut t = BTreeMap::new();
    let specs: &[(&str, &[usize])] = &[
        ("model.embed_tokens.weight", &[VOCAB, HIDDEN]),
        ("model.layers.0.input_layernorm.weight", &[HIDDEN]),
        ("model.layers.0.self_attn.q_proj.weight", &[HIDDEN, HIDDEN]),
        ("model.layers.0.self_attn.k_proj.weight", &[KV_DIM, HIDDEN]),
        ("model.layers.0.self_attn.v_proj.weight", &[KV_DIM, HIDDEN]),
        ("model.layers.0.self_attn.o_proj.weight", &[HIDDEN, HIDDEN]),
        ("model.layers.0.post_attention_layernorm.weight", &[HIDDEN]),
        (
            "model.layers.0.mlp.gate_proj.weight",
            &[INTERMEDIATE, HIDDEN],
        ),
        ("model.layers.0.mlp.up_proj.weight", &[INTERMEDIATE, HIDDEN]),
        (
            "model.layers.0.mlp.down_proj.weight",
            &[HIDDEN, INTERMEDIATE],
        ),
        ("model.norm.weight", &[HIDDEN]),
        ("lm_head.weight", &[VOCAB, HIDDEN]),
    ];
    for (name, shape) in specs {
        let len: usize = shape.iter().product();
        t.insert((*name).to_string(), (vec![0.01f32; len], shape.to_vec()));
    }
    t
}

fn write_safetensors_source(dir: &std::path::Path) -> std::path::PathBuf {
    let st_path = dir.join("model.safetensors");
    let tensors = llama_tensors();
    save_safetensors(&st_path, &tensors).expect("write safetensors");
    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": ARCH,
        "hidden_size": HIDDEN,
        "num_hidden_layers": 1,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "vocab_size": VOCAB,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": CONTEXT,
        "rope_theta": ROPE_THETA,
        "rms_norm_eps": RMS_EPS,
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");
    st_path
}

fn write_apr_source(dir: &std::path::Path) -> std::path::PathBuf {
    let apr_path = dir.join("model.apr");
    let mut meta = AprV2Metadata::new(ARCH);
    meta.model_type = ARCH.to_string();
    meta.architecture = Some(ARCH.to_string());
    meta.hidden_size = Some(HIDDEN);
    meta.num_layers = Some(1);
    meta.num_heads = Some(HEADS);
    meta.num_kv_heads = Some(KV_HEADS);
    meta.vocab_size = Some(VOCAB);
    meta.intermediate_size = Some(INTERMEDIATE);
    meta.max_position_embeddings = Some(CONTEXT);
    meta.rope_theta = Some(ROPE_THETA);
    meta.rms_norm_eps = Some(RMS_EPS);
    meta.chat_template = Some("{% for m in messages %}{{ m.content }}{% endfor %}".to_string());
    meta.custom.insert(
        "tokenizer.vocabulary".to_string(),
        serde_json::json!(["<bos>", "hello", "world"]),
    );

    let mut writer = AprV2Writer::new(meta);
    for (name, (data, shape)) in llama_tensors() {
        writer.add_f32_tensor(&name, shape, &data);
    }
    let bytes = writer.write().expect("serialize apr");
    std::fs::write(&apr_path, bytes).expect("write apr");
    apr_path
}

fn write_gguf_source(dir: &std::path::Path) -> std::path::PathBuf {
    let gguf_path = dir.join("model.gguf");
    let tensors: Vec<GgufTensor> = llama_tensors()
        .into_iter()
        .map(|(name, (data, shape))| {
            let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            GgufTensor {
                name,
                shape: shape.into_iter().map(|d| d as u64).collect(),
                dtype: GgmlType::F32,
                data: bytes,
            }
        })
        .collect();

    let metadata = vec![
        (
            "general.architecture".to_string(),
            GgufValue::String(ARCH.to_string()),
        ),
        (
            "llama.embedding_length".to_string(),
            GgufValue::Uint32(HIDDEN as u32),
        ),
        ("llama.block_count".to_string(), GgufValue::Uint32(1)),
        (
            "llama.attention.head_count".to_string(),
            GgufValue::Uint32(HEADS as u32),
        ),
        (
            "llama.attention.head_count_kv".to_string(),
            GgufValue::Uint32(KV_HEADS as u32),
        ),
        (
            "llama.feed_forward_length".to_string(),
            GgufValue::Uint32(INTERMEDIATE as u32),
        ),
        (
            "llama.context_length".to_string(),
            GgufValue::Uint32(CONTEXT as u32),
        ),
        (
            "llama.rope.freq_base".to_string(),
            GgufValue::Float32(ROPE_THETA),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon".to_string(),
            GgufValue::Float32(RMS_EPS),
        ),
    ];

    let mut file = std::fs::File::create(&gguf_path).expect("create gguf");
    export_tensors_to_gguf(&mut file, &tensors, &metadata).expect("write gguf");
    gguf_path
}

fn check_output_settings(meta: &AprV2Metadata) -> Vec<String> {
    let mut diffs = Vec::new();
    if meta.architecture.as_deref() != Some(ARCH) {
        diffs.push(format!("arch={:?}", meta.architecture));
    }
    if meta.num_heads != Some(HEADS) {
        diffs.push(format!("num_heads={:?}", meta.num_heads));
    }
    if meta.num_kv_heads != Some(KV_HEADS) {
        diffs.push(format!("num_kv_heads={:?}", meta.num_kv_heads));
    }
    if meta
        .rope_theta
        .map_or(true, |v| (v - ROPE_THETA).abs() > 1e-1)
    {
        diffs.push(format!("rope_theta={:?}", meta.rope_theta));
    }
    if meta
        .rms_norm_eps
        .map_or(true, |v| (v - RMS_EPS).abs() > 1e-8)
    {
        diffs.push(format!("rms_norm_eps={:?}", meta.rms_norm_eps));
    }
    if meta.max_position_embeddings != Some(CONTEXT) {
        diffs.push(format!("context={:?}", meta.max_position_embeddings));
    }
    diffs
}

fn check_single_case(
    src_kind: &str,
    src_path: &std::path::Path,
    scheme_name: &str,
    scheme: QuantizationType,
) -> std::result::Result<(), String> {
    let out_dir = TempDir::new().expect("out tempdir");
    let out_path = out_dir.path().join(format!("{src_kind}-{scheme_name}.apr"));
    let opts = ConvertOptions {
        quantize: Some(scheme),
        ..Default::default()
    };
    apr_convert(src_path, &out_path, opts)
        .map_err(|e| format!("{src_kind}x{scheme_name}: convert err: {e}"))?;
    let bytes = std::fs::read(&out_path).expect("read output apr");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse output apr");
    let mut diffs = check_output_settings(reader.metadata());
    if src_kind == "apr" {
        if !reader
            .metadata()
            .custom
            .contains_key("tokenizer.vocabulary")
        {
            diffs.push("tokenizer.vocabulary=missing".to_string());
        }
        if reader.metadata().chat_template.is_none() {
            diffs.push("chat_template=None".to_string());
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(format!("{src_kind}x{scheme_name}: {}", diffs.join(", ")))
    }
}

#[test]
fn quantizing_keeps_settings_matrix_12_cases() {
    let schemes = [
        ("fp16", QuantizationType::Fp16),
        ("int8", QuantizationType::Int8),
        ("int4", QuantizationType::Int4),
        ("q4k", QuantizationType::Q4K),
    ];
    let sources = ["safetensors", "apr", "gguf"];

    let mut failures = Vec::new();
    let mut passes = 0usize;

    for src_kind in sources {
        let src_dir = TempDir::new().expect("src tempdir");
        let src_path = match src_kind {
            "safetensors" => write_safetensors_source(src_dir.path()),
            "apr" => write_apr_source(src_dir.path()),
            "gguf" => write_gguf_source(src_dir.path()),
            _ => unreachable!(),
        };

        for (scheme_name, scheme) in schemes {
            match check_single_case(src_kind, &src_path, scheme_name, scheme) {
                Ok(()) => passes += 1,
                Err(msg) => failures.push(msg),
            }
        }
    }

    assert!(
        failures.is_empty(),
        "passed {passes}/12; {} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn q4k_refuses_unstated_head_count() {
    let dir = TempDir::new().expect("tempdir");
    let out_path = dir.path().join("unstated.apr");
    let tensors = llama_tensors();
    let res = save_model_tensors_q4k(&tensors, &out_path, None, None);
    let err = res
        .expect_err("save_model_tensors_q4k without config must refuse unstated head count")
        .to_string();
    assert!(
        err.contains("config.json") && err.contains("num_attention_heads"),
        "refusal must tell user to place config.json with num_attention_heads beside the file; got: {err}"
    );
}

#[test]
fn apr_with_sibling_config_json_wins_and_header_fills_rest() {
    // Case A: .apr header has no heads, sibling config.json states them
    let dir_a = TempDir::new().expect("dir_a");
    let apr_a = dir_a.path().join("model.apr");
    let mut meta_a = AprV2Metadata::new(ARCH);
    meta_a.architecture = Some(ARCH.to_string());
    meta_a.hidden_size = Some(HIDDEN);
    meta_a.num_layers = Some(1);
    meta_a.rope_theta = Some(ROPE_THETA);
    meta_a.rms_norm_eps = Some(RMS_EPS);
    meta_a.max_position_embeddings = Some(CONTEXT);
    meta_a.chat_template = Some("tpl-a".to_string());
    meta_a.custom.insert(
        "tokenizer.vocabulary".to_string(),
        serde_json::json!(["<bos>", "a"]),
    );
    let mut w_a = AprV2Writer::new(meta_a);
    for (name, (data, shape)) in llama_tensors() {
        w_a.add_f32_tensor(&name, shape, &data);
    }
    std::fs::write(&apr_a, w_a.write().expect("ser")).expect("write apr_a");
    std::fs::write(
        dir_a.path().join("config.json"),
        serde_json::json!({
            "model_type": ARCH,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
        })
        .to_string(),
    )
    .expect("write config_a");

    let out_a = dir_a.path().join("out-q4k.apr");
    apr_convert(
        &apr_a,
        &out_a,
        ConvertOptions {
            quantize: Some(QuantizationType::Q4K),
            ..Default::default()
        },
    )
    .expect("q4k with sibling config.json must succeed");
    let r_a = AprV2Reader::from_bytes(&std::fs::read(&out_a).expect("read out_a")).expect("parse");
    assert_eq!(r_a.metadata().num_heads, Some(HEADS));
    assert_eq!(r_a.metadata().num_kv_heads, Some(KV_HEADS));
    assert_eq!(r_a.metadata().rope_theta, Some(ROPE_THETA));
    assert_eq!(r_a.metadata().chat_template.as_deref(), Some("tpl-a"));
    assert!(r_a.metadata().custom.contains_key("tokenizer.vocabulary"));

    // Case B: .apr header and sibling config.json disagree -> config.json wins where stated
    let dir_b = TempDir::new().expect("dir_b");
    let apr_b = write_apr_source(dir_b.path());
    std::fs::write(
        dir_b.path().join("config.json"),
        serde_json::json!({
            "model_type": "mistral",
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "max_position_embeddings": 16384,
        })
        .to_string(),
    )
    .expect("write config_b");
    let out_b = dir_b.path().join("out-fp16.apr");
    apr_convert(
        &apr_b,
        &out_b,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect("fp16 with overriding config.json");
    let r_b = AprV2Reader::from_bytes(&std::fs::read(&out_b).expect("read out_b")).expect("parse");
    assert_eq!(r_b.metadata().architecture.as_deref(), Some("mistral"));
    assert_eq!(r_b.metadata().num_heads, Some(8));
    assert_eq!(r_b.metadata().num_kv_heads, Some(4));
    assert_eq!(r_b.metadata().max_position_embeddings, Some(16384));
    assert!(r_b.metadata().custom.contains_key("tokenizer.vocabulary"));
    assert!(r_b.metadata().chat_template.is_some());
}

#[test]
fn whisper_config_json_attention_heads_accepted() {
    let dir = TempDir::new().expect("whisper dir");
    let st_path = dir.path().join("model.safetensors");
    save_safetensors(&st_path, &llama_tensors()).expect("write st");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "whisper",
            "d_model": HIDDEN,
            "encoder_attention_heads": 6,
            "decoder_attention_heads": 6,
            "max_target_positions": 448,
        })
        .to_string(),
    )
    .expect("write whisper config.json");

    let out = dir.path().join("whisper-q4k.apr");
    apr_convert(
        &st_path,
        &out,
        ConvertOptions {
            quantize: Some(QuantizationType::Q4K),
            ..Default::default()
        },
    )
    .expect("whisper config.json with encoder_attention_heads must not be refused");
    let r = AprV2Reader::from_bytes(&std::fs::read(&out).expect("read out")).expect("parse");
    assert_eq!(r.metadata().architecture.as_deref(), Some("whisper"));
    assert_eq!(r.metadata().num_heads, Some(6));
}

#[test]
fn sibling_config_omitted_fields_preserve_apr_header_and_stated_defaults_win() {
    // Case 1: sibling config.json omits num_key_value_heads, intermediate_size,
    // rope_theta, rms_norm_eps, and model_type. None of those loader defaults
    // may clobber the .apr header's values (including rope_type=2).
    let dir_a = TempDir::new().expect("dir_a");
    let apr_a = dir_a.path().join("qwen2.apr");
    let mut meta_a = AprV2Metadata::new("qwen2");
    meta_a.architecture = Some("qwen2".to_string());
    meta_a.hidden_size = Some(HIDDEN);
    meta_a.num_layers = Some(1);
    meta_a.num_heads = Some(HEADS);
    meta_a.num_kv_heads = Some(KV_HEADS);
    meta_a.intermediate_size = Some(INTERMEDIATE);
    meta_a.rope_theta = Some(ROPE_THETA);
    meta_a.rope_type = Some(2);
    meta_a.rms_norm_eps = Some(RMS_EPS);
    meta_a.max_position_embeddings = Some(CONTEXT);
    let mut w_a = AprV2Writer::new(meta_a);
    for (name, (data, shape)) in llama_tensors() {
        w_a.add_f32_tensor(&name, shape, &data);
    }
    std::fs::write(&apr_a, w_a.write().expect("ser")).expect("write apr_a");
    std::fs::write(
        dir_a.path().join("config.json"),
        serde_json::json!({
            "hidden_size": HIDDEN,
            "num_attention_heads": HEADS,
        })
        .to_string(),
    )
    .expect("write partial config.json");

    let out_a = dir_a.path().join("out-a.apr");
    apr_convert(
        &apr_a,
        &out_a,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect("fp16 convert with partial sibling config.json");
    let r_a = AprV2Reader::from_bytes(&std::fs::read(&out_a).expect("read out_a")).expect("parse");
    assert_eq!(r_a.metadata().num_kv_heads, Some(KV_HEADS));
    assert_eq!(r_a.metadata().intermediate_size, Some(INTERMEDIATE));
    assert_eq!(r_a.metadata().rope_theta, Some(ROPE_THETA));
    assert_eq!(r_a.metadata().rope_type, Some(2));
    assert_eq!(r_a.metadata().rms_norm_eps, Some(RMS_EPS));

    // Case 2: sibling config.json explicitly states rope_theta=10000.0 and
    // rms_norm_eps=1e-6 (equal to loader defaults) -> stated values must win
    // over the .apr header's 500000.0 and 1e-5.
    let dir_b = TempDir::new().expect("dir_b");
    let apr_b = write_apr_source(dir_b.path());
    std::fs::write(
        dir_b.path().join("config.json"),
        serde_json::json!({
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
        })
        .to_string(),
    )
    .expect("write stated-default config.json");

    let out_b = dir_b.path().join("out-b.apr");
    apr_convert(
        &apr_b,
        &out_b,
        ConvertOptions {
            quantize: Some(QuantizationType::Int8),
            ..Default::default()
        },
    )
    .expect("int8 convert with stated-default config.json");
    let r_b = AprV2Reader::from_bytes(&std::fs::read(&out_b).expect("read out_b")).expect("parse");
    assert_eq!(r_b.metadata().rope_theta, Some(10000.0));
    assert_eq!(r_b.metadata().rms_norm_eps, Some(1e-6));
    assert_eq!(r_b.metadata().num_heads, Some(HEADS));
    assert_eq!(r_b.metadata().num_kv_heads, Some(KV_HEADS));
    // Case 3: sibling config.json states a DIFFERENT num_attention_heads and omits
    // num_key_value_heads -> num_kv_heads must follow the stated head count, never
    // keep the .apr header's stale num_kv_heads.
    let dir_c = TempDir::new().expect("dir_c");
    let apr_c = write_apr_source(dir_c.path()); // header: HEADS=6, KV_HEADS=2
    std::fs::write(
        dir_c.path().join("config.json"),
        serde_json::json!({
            "num_attention_heads": 12,
        })
        .to_string(),
    )
    .expect("write changed-heads config.json");
    let out_c = dir_c.path().join("out-c.apr");
    apr_convert(
        &apr_c,
        &out_c,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect("fp16 convert with changed num_attention_heads");
    let r_c = AprV2Reader::from_bytes(&std::fs::read(&out_c).expect("read out_c")).expect("parse");
    assert_eq!(r_c.metadata().num_heads, Some(12));
    assert_eq!(
        r_c.metadata().num_kv_heads,
        Some(12),
        "omitted num_key_value_heads with changed num_attention_heads must equal stated heads"
    );
}

#[test]
fn unstated_head_counts_refused_for_fp16_int8_int4_and_never_guessed() {
    let dir = TempDir::new().expect("unstated heads dir");
    let st_path = dir.path().join("model.safetensors");
    save_safetensors(&st_path, &llama_tensors()).expect("write st");

    for (label, scheme) in [
        ("q4k", Some(QuantizationType::Q4K)),
        ("fp16", Some(QuantizationType::Fp16)),
        ("int8", Some(QuantizationType::Int8)),
        ("int4", Some(QuantizationType::Int4)),
        ("compress-only", None),
    ] {
        let out = dir.path().join(format!("out-{label}.apr"));
        let err = apr_convert(
            &st_path,
            &out,
            ConvertOptions {
                quantize: scheme,
                compress: if scheme.is_none() {
                    Some(crate::format::Compression::ZstdDefault)
                } else {
                    None
                },
                ..Default::default()
            },
        )
        .expect_err(&format!("{label} must refuse unstated num_heads"));
        let msg = err.to_string();
        assert!(
            msg.contains("num_heads") && msg.contains("config.json"),
            "{label}: expected actionable num_heads/config.json refusal, got: {msg}"
        );
        assert!(
            !out.exists(),
            "{label}: refused convert must not write file"
        );
    }

    // Stated num_attention_heads: 0 must also be refused before writing.
    let zero_dir = TempDir::new().expect("zero heads dir");
    let zero_st = zero_dir.path().join("model.safetensors");
    save_safetensors(&zero_st, &llama_tensors()).expect("write zero st");
    std::fs::write(
        zero_dir.path().join("config.json"),
        serde_json::json!({ "num_attention_heads": 0 }).to_string(),
    )
    .expect("write zero config");
    let zero_out = zero_dir.path().join("zero.apr");
    let err = apr_convert(
        &zero_st,
        &zero_out,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect_err("num_attention_heads=0 must be refused");
    assert!(err.to_string().contains("num_heads"), "got: {err}");
    assert!(
        !zero_out.exists(),
        "refused zero-head convert must not write file"
    );

    // Fallback save_model_tensors_with_config must leave num_heads/num_kv_heads
    // unset rather than guessing hidden_size / 64.
    let raw_out = dir.path().join("raw.apr");
    crate::format::converter::save_model_tensors_with_config(
        &llama_tensors(),
        &raw_out,
        None,
        None,
        None,
    )
    .expect("unquantized fallback save");
    let r = AprV2Reader::from_bytes(&std::fs::read(&raw_out).expect("read raw")).expect("parse");
    assert_eq!(r.metadata().num_heads, None);
    assert_eq!(r.metadata().num_kv_heads, None);
}

#[test]
fn alias_only_apr_header_still_converts() {
    let dir = TempDir::new().expect("dir");
    let apr = dir.path().join("model.apr");
    let mut meta = AprV2Metadata::new(ARCH);
    meta.architecture = Some(ARCH.to_string());
    meta.custom
        .insert("num_attention_heads".to_string(), serde_json::json!(HEADS));
    meta.custom.insert(
        "num_key_value_heads".to_string(),
        serde_json::json!(KV_HEADS),
    );
    let mut w = AprV2Writer::new(meta);
    for (name, (data, shape)) in llama_tensors() {
        w.add_f32_tensor(&name, shape, &data);
    }
    std::fs::write(&apr, w.write().expect("ser")).expect("write");
    let out = dir.path().join("out.apr");
    let opts = ConvertOptions {
        quantize: Some(QuantizationType::Fp16),
        ..Default::default()
    };
    apr_convert(&apr, &out, opts).expect("head count is stated in the header, must convert");
    let r = AprV2Reader::from_bytes(&std::fs::read(&out).expect("read out")).expect("parse");
    assert_eq!(r.metadata().num_heads, Some(HEADS));
    assert_eq!(r.metadata().num_kv_heads, Some(KV_HEADS));
    assert!(!r.metadata().custom.contains_key("num_attention_heads"));
    assert!(!r.metadata().custom.contains_key("num_key_value_heads"));
}

#[test]
fn rwkv7_without_num_heads_still_converts() {
    let dir = TempDir::new().expect("dir");
    let st = dir.path().join("model.safetensors");
    let mut t = BTreeMap::new();
    t.insert(
        "model.embeddings.weight".to_string(),
        (vec![0.01f32; 256 * 128], vec![256, 128]),
    );
    t.insert(
        "model.blocks.0.att.receptance.weight".to_string(),
        (vec![0.01f32; 128 * 128], vec![128, 128]),
    );
    t.insert(
        "model.blocks.0.att.key.weight".to_string(),
        (vec![0.01f32; 128 * 128], vec![128, 128]),
    );
    t.insert(
        "model.blocks.0.att.value.weight".to_string(),
        (vec![0.01f32; 128 * 128], vec![128, 128]),
    );
    t.insert(
        "model.blocks.0.att.output.weight".to_string(),
        (vec![0.01f32; 128 * 128], vec![128, 128]),
    );
    t.insert(
        "model.blocks.0.ffn.key.weight".to_string(),
        (vec![0.01f32; 256 * 128], vec![256, 128]),
    );
    t.insert(
        "model.blocks.0.ffn.value.weight".to_string(),
        (vec![0.01f32; 128 * 256], vec![128, 256]),
    );
    t.insert(
        "model.head.weight".to_string(),
        (vec![0.01f32; 256 * 128], vec![256, 128]),
    );
    save_safetensors(&st, &t).expect("st");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "architectures": ["Rwkv7ForCausalLM"],
            "model_type": "rwkv7",
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "vocab_size": 256,
            "head_dim": 64,
        })
        .to_string(),
    )
    .expect("config");
    let out = dir.path().join("out.apr");
    let opts = ConvertOptions {
        quantize: Some(QuantizationType::Fp16),
        ..Default::default()
    };
    apr_convert(&st, &out, opts).expect("RWKV-7 intentionally omits num_attention_heads");
    let r = AprV2Reader::from_bytes(&std::fs::read(&out).expect("read out")).expect("parse");
    assert_eq!(r.metadata().architecture.as_deref(), Some("rwkv7"));
    assert_eq!(r.metadata().num_heads, None);
}

#[test]
fn unstated_heads_internlm2_and_gguf_attn_names_are_refused() {
    for (label, attn_name) in [
        ("internlm2-wqkv", "model.layers.0.attention.wqkv.weight"),
        ("gguf-attn-qkv", "model.layers.0.attn_qkv.weight"),
        ("gguf-attn-q", "blk.0.attn_q.weight"),
        ("gguf-attn-k", "blk.0.attn_k.weight"),
    ] {
        let dir = TempDir::new().expect("dir");
        let st = dir.path().join("model.safetensors");
        let mut t = BTreeMap::new();
        t.insert(
            "model.embed_tokens.weight".to_string(),
            (vec![0.01f32; 256 * 128], vec![256, 128]),
        );
        t.insert(
            attn_name.to_string(),
            (vec![0.01f32; 128 * 128], vec![128, 128]),
        );
        save_safetensors(&st, &t).expect("st");
        let out = dir.path().join("out.apr");
        let opts = ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        };
        let res = apr_convert(&st, &out, opts);
        assert!(
            res.is_err(),
            "{label}: no config.json, heads unstated, yet a file was written"
        );
        assert!(
            !out.exists(),
            "{label}: refused convert must not write file"
        );
    }
}

#[test]
fn unstated_heads_with_query_key_and_fused_attn_names_are_refused() {
    for (label, attn_names) in [
        (
            "bert-query-key",
            vec![
                "encoder.layer.0.attention.self.query.weight",
                "encoder.layer.0.attention.self.key.weight",
                "encoder.layer.0.attention.self.value.weight",
            ],
        ),
        (
            "falcon-qkv",
            vec!["transformer.h.0.self_attention.query_key_value.weight"],
        ),
        ("gpt2-c-attn", vec!["transformer.h.0.attn.c_attn.weight"]),
    ] {
        let dir = TempDir::new().expect("dir");
        let st = dir.path().join("model.safetensors");
        let mut t = BTreeMap::new();
        t.insert(
            "embeddings.word_embeddings.weight".to_string(),
            (vec![0.01f32; 256 * 128], vec![256, 128]),
        );
        for name in attn_names {
            t.insert(name.to_string(), (vec![0.01f32; 128 * 128], vec![128, 128]));
        }
        save_safetensors(&st, &t).expect("st");
        let out = dir.path().join("out.apr");
        let opts = ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        };
        let res = apr_convert(&st, &out, opts);
        assert!(
            res.is_err(),
            "{label}: no config.json, heads unstated, yet a file was written"
        );
        assert!(
            !out.exists(),
            "{label}: refused convert must not write file"
        );
    }
}
