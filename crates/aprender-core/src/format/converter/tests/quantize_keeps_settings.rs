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
