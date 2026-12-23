#![cfg(feature = "inference")]
#![allow(clippy::expect_used, clippy::panic)]

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
use aprender::format::{apr_import, ImportOptions};
use aprender::serialization::safetensors::save_safetensors;
use realizar::apr::{AprV2Model, MappedAprModel};
use realizar::apr_transformer::AprTransformer;
use realizar::gguf::{MappedGGUFModel, OwnedQuantizedModel};
use realizar::safetensors_infer::SafetensorsToAprConverter;
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::TempDir;

const VOCAB: usize = 32;
const HIDDEN: usize = 16;
const NUM_LAYERS: usize = 2;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 2;
const INTER: usize = 32;
const TOKENS: [u32; 4] = [1, 5, 11, 2];

fn det_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut vals: Vec<f32> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        })
        .collect();
    let mean = vals.iter().sum::<f32>() / (len as f32);
    for v in &mut vals {
        *v -= mean;
    }
    vals
}

fn det_norms(len: usize, seed: u64) -> Vec<f32> {
    det_weights(len, seed, 0.15)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn write_tiny_safetensors(dir: &Path, arch: &str) -> std::path::PathBuf {
    let st_path = dir.join("model.safetensors");
    let cfg_path = dir.join("config.json");

    let needs_qkv_bias = matches!(arch, "qwen2" | "phi" | "falcon");
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        (det_weights(VOCAB * HIDDEN, 1, 0.15), vec![VOCAB, HIDDEN]),
    );
    for l in 0..NUM_LAYERS {
        let s = (l as u64 + 1) * 100;
        tensors.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            (det_norms(HIDDEN, s + 1), vec![HIDDEN]),
        );
        tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            (
                det_weights(HIDDEN * HIDDEN, s + 2, 0.15),
                vec![HIDDEN, HIDDEN],
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            (
                det_weights(HIDDEN * HIDDEN, s + 3, 0.15),
                vec![HIDDEN, HIDDEN],
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            (
                det_weights(HIDDEN * HIDDEN, s + 4, 0.15),
                vec![HIDDEN, HIDDEN],
            ),
        );
        if needs_qkv_bias {
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_proj.bias"),
                (vec![0.0f32; HIDDEN], vec![HIDDEN]),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_proj.bias"),
                (vec![0.0f32; HIDDEN], vec![HIDDEN]),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.v_proj.bias"),
                (vec![0.0f32; HIDDEN], vec![HIDDEN]),
            );
        }
        tensors.insert(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            (
                det_weights(HIDDEN * HIDDEN, s + 5, 0.15),
                vec![HIDDEN, HIDDEN],
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            (det_norms(HIDDEN, s + 6), vec![HIDDEN]),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            (
                det_weights(INTER * HIDDEN, s + 7, 0.15),
                vec![INTER, HIDDEN],
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            (
                det_weights(INTER * HIDDEN, s + 8, 0.15),
                vec![INTER, HIDDEN],
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            (
                det_weights(HIDDEN * INTER, s + 9, 0.15),
                vec![HIDDEN, INTER],
            ),
        );
    }
    tensors.insert(
        "model.norm.weight".to_string(),
        (det_norms(HIDDEN, 900), vec![HIDDEN]),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        (det_weights(VOCAB * HIDDEN, 901, 0.15), vec![VOCAB, HIDDEN]),
    );
    save_safetensors(&st_path, &tensors).expect("save safetensors");

    let cfg = serde_json::json!({
        "model_type": arch,
        "hidden_size": HIDDEN,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "vocab_size": VOCAB,
        "intermediate_size": INTER,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6
    });
    std::fs::write(&cfg_path, cfg.to_string()).expect("write config.json");
    st_path
}

fn write_tiny_gguf(path: &Path, arch: &str) {
    let needs_qkv_bias = matches!(arch, "qwen2" | "phi" | "falcon");
    let mut tensors = vec![GgufTensor {
        name: "token_embd.weight".to_string(),
        shape: vec![HIDDEN as u64, VOCAB as u64],
        dtype: GgmlType::F32,
        data: f32_to_le_bytes(&det_weights(VOCAB * HIDDEN, 1, 0.15)),
    }];

    for l in 0..NUM_LAYERS {
        let s = (l as u64 + 1) * 100;
        tensors.push(GgufTensor {
            name: format!("blk.{l}.attn_norm.weight"),
            shape: vec![HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_norms(HIDDEN, s + 1)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.attn_q.weight"),
            shape: vec![HIDDEN as u64, HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(HIDDEN * HIDDEN, s + 2, 0.15)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.attn_k.weight"),
            shape: vec![HIDDEN as u64, HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(HIDDEN * HIDDEN, s + 3, 0.15)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.attn_v.weight"),
            shape: vec![HIDDEN as u64, HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(HIDDEN * HIDDEN, s + 4, 0.15)),
        });
        if needs_qkv_bias {
            for proj in ["attn_q", "attn_k", "attn_v"] {
                tensors.push(GgufTensor {
                    name: format!("blk.{l}.{proj}.bias"),
                    shape: vec![HIDDEN as u64],
                    dtype: GgmlType::F32,
                    data: f32_to_le_bytes(&vec![0.0f32; HIDDEN]),
                });
            }
        }
        tensors.push(GgufTensor {
            name: format!("blk.{l}.attn_output.weight"),
            shape: vec![HIDDEN as u64, HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(HIDDEN * HIDDEN, s + 5, 0.15)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.ffn_norm.weight"),
            shape: vec![HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_norms(HIDDEN, s + 6)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.ffn_gate.weight"),
            shape: vec![HIDDEN as u64, INTER as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(INTER * HIDDEN, s + 7, 0.15)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.ffn_up.weight"),
            shape: vec![HIDDEN as u64, INTER as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(INTER * HIDDEN, s + 8, 0.15)),
        });
        tensors.push(GgufTensor {
            name: format!("blk.{l}.ffn_down.weight"),
            shape: vec![INTER as u64, HIDDEN as u64],
            dtype: GgmlType::F32,
            data: f32_to_le_bytes(&det_weights(HIDDEN * INTER, s + 9, 0.15)),
        });
    }
    tensors.push(GgufTensor {
        name: "output_norm.weight".to_string(),
        shape: vec![HIDDEN as u64],
        dtype: GgmlType::F32,
        data: f32_to_le_bytes(&det_norms(HIDDEN, 900)),
    });
    tensors.push(GgufTensor {
        name: "output.weight".to_string(),
        shape: vec![HIDDEN as u64, VOCAB as u64],
        dtype: GgmlType::F32,
        data: f32_to_le_bytes(&det_weights(VOCAB * HIDDEN, 901, 0.15)),
    });

    let vocab_tokens: Vec<String> = (0..VOCAB).map(|i| format!("tok{i}")).collect();
    let metadata = vec![
        (
            "general.architecture".to_string(),
            GgufValue::String(arch.to_string()),
        ),
        (
            format!("{arch}.embedding_length"),
            GgufValue::Uint32(HIDDEN as u32),
        ),
        (
            format!("{arch}.block_count"),
            GgufValue::Uint32(NUM_LAYERS as u32),
        ),
        (
            format!("{arch}.attention.head_count"),
            GgufValue::Uint32(NUM_HEADS as u32),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            GgufValue::Uint32(NUM_KV_HEADS as u32),
        ),
        (
            format!("{arch}.feed_forward_length"),
            GgufValue::Uint32(INTER as u32),
        ),
        (format!("{arch}.context_length"), GgufValue::Uint32(64)),
        (
            format!("{arch}.vocab_size"),
            GgufValue::Uint32(VOCAB as u32),
        ),
        (
            format!("{arch}.rope.freq_base"),
            GgufValue::Float32(10_000.0),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufValue::Float32(1e-6),
        ),
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            GgufValue::Float32(1e-6),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::ArrayString(vocab_tokens),
        ),
    ];

    let mut bytes = Vec::new();
    export_tensors_to_gguf(&mut bytes, &tensors, &metadata).expect("export gguf");
    std::fs::write(path, &bytes).expect("write gguf");
}

#[test]
fn safetensors_to_apr_cpu_logit_parity_all_six_architectures() {
    let root = TempDir::new().expect("tempdir");

    // Compute NORM baseline logits on identical weights ("llama") to verify NEOX architectures
    // genuinely exercise split-half RoPE and diverge from NORM.
    let llama_dir = root.path().join("llama_base");
    std::fs::create_dir_all(&llama_dir).expect("mkdir");
    let llama_st = write_tiny_safetensors(&llama_dir, "llama");
    let llama_logits = SafetensorsToAprConverter::convert(&llama_st)
        .expect("convert llama safetensors")
        .forward(&TOKENS)
        .expect("forward llama safetensors");

    for arch in ["gemma2", "falcon", "starcoder2", "phi", "qwen2", "llama"] {
        let dir = root.path().join(arch);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let st_path = write_tiny_safetensors(&dir, arch);
        let apr_path = dir.join("imported.apr");

        let st_logits = SafetensorsToAprConverter::convert(&st_path)
            .expect("load original safetensors")
            .forward(&TOKENS)
            .expect("forward original safetensors");

        apr_import(
            st_path.to_str().expect("utf8 path"),
            &apr_path,
            ImportOptions::default(),
        )
        .expect("apr_import safetensors");

        let apr_v2 = AprV2Model::load(&apr_path).expect("AprV2Model::load");
        let expected_rope = if arch == "llama" { 0 } else { 2 };
        assert_eq!(
            apr_v2.metadata().rope_type,
            Some(expected_rope),
            "imported .apr metadata rope_type mismatch for '{arch}'"
        );
        let apr_v2_logits = apr_v2.forward(&TOKENS).expect("AprV2Model::forward");
        let apr_tr_logits = AprTransformer::from_apr_file(&apr_path)
            .expect("AprTransformer::from_apr_file")
            .forward(&TOKENS)
            .expect("AprTransformer::forward");

        let diff_v2 = max_abs_diff(&st_logits, &apr_v2_logits);
        assert!(
            diff_v2 < 1e-4,
            "SafeTensors vs AprV2Model logits diverged for '{arch}': max_abs_diff={diff_v2}"
        );
        let diff_tr = max_abs_diff(&st_logits, &apr_tr_logits);
        assert!(
            diff_tr < 1e-4,
            "SafeTensors vs AprTransformer logits diverged for '{arch}': max_abs_diff={diff_tr}"
        );

        if arch != "llama" {
            let diff_norm = max_abs_diff(&apr_v2_logits, &llama_logits);
            assert!(
                diff_norm > 1e-4,
                "NEOX arch '{arch}' logits matched NORM llama (diff={diff_norm}); RoPE not exercised"
            );
        }
    }
}

#[test]
fn gguf_to_apr_cpu_logit_parity_supported_architectures() {
    let root = TempDir::new().expect("tempdir");

    // Architectures whose `<arch>.*` keys are parsed by `GgufReader::is_config_key`
    // (`reader_parsing.rs:144`) and admitted by `arch_registry::KNOWN_GGUF_ARCHS`:
    // `phi` (NEOX), `qwen2` (NEOX), `llama` (NORM).
    // Note: `gemma2`, `falcon`, and `starcoder2` cannot be imported from GGUF via
    // `aprender-core`'s `apr_import` because `GgufReader::is_config_key` only whitelists
    // 9 key prefixes (omitting `gemma2.`, `falcon.`, `starcoder2.`), and
    // `KNOWN_GGUF_ARCHS` also omits `starcoder2`. Those three are covered end-to-end
    // through the SafeTensors importer in `safetensors_to_apr_cpu_logit_parity_all_six_architectures`.
    for (arch, expected_rope) in [("phi", 2u32), ("qwen2", 2), ("llama", 0)] {
        let dir = root.path().join(arch);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let gguf_path = dir.join("model.gguf");
        let apr_path = dir.join("imported.apr");
        write_tiny_gguf(&gguf_path, arch);

        let mapped_gguf = MappedGGUFModel::from_path(&gguf_path).expect("mmap gguf");
        let mut gguf_model = OwnedQuantizedModel::from_mapped(&mapped_gguf).expect("load gguf");
        assert_eq!(gguf_model.config_mut().rope_type, expected_rope);
        let gguf_logits = gguf_model.forward(&TOKENS).expect("forward gguf");

        apr_import(
            gguf_path.to_str().expect("utf8 path"),
            &apr_path,
            ImportOptions::default(),
        )
        .expect("apr_import gguf");

        let mapped_apr = MappedAprModel::from_path(&apr_path).expect("mmap imported apr");
        let mut apr_model = OwnedQuantizedModel::from_apr(&mapped_apr).expect("load imported apr");
        assert_eq!(apr_model.config_mut().rope_type, expected_rope);
        let apr_logits = apr_model.forward(&TOKENS).expect("forward imported apr");

        let diff = max_abs_diff(&gguf_logits, &apr_logits);
        assert!(
            diff < 1e-4,
            "GGUF vs imported APR logits diverged for '{arch}': max_abs_diff={diff}"
        );

        // Non-vacuity check: flipping rope_type on the same model must change logits.
        apr_model.config_mut().rope_type = if expected_rope == 2 { 0 } else { 2 };
        let flipped_logits = apr_model
            .forward(&TOKENS)
            .expect("forward with flipped rope_type");
        let flip_diff = max_abs_diff(&apr_logits, &flipped_logits);
        assert!(
            flip_diff > 1e-4,
            "flipping rope_type on '{arch}' did not change logits (diff={flip_diff})"
        );
    }
}

#[test]
fn safetensors_architectures_only_gemma2_without_model_type_matches_cpu_logits() {
    let root = TempDir::new().expect("tempdir");

    let llama_dir = root.path().join("llama_base");
    std::fs::create_dir_all(&llama_dir).expect("mkdir");
    let llama_st = write_tiny_safetensors(&llama_dir, "llama");
    let llama_logits = SafetensorsToAprConverter::convert(&llama_st)
        .expect("convert llama safetensors")
        .forward(&TOKENS)
        .expect("forward llama safetensors");

    let dir = root.path().join("gemma2_arch_only");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let st_path = write_tiny_safetensors(&dir, "gemma2");
    // Replace config.json with HuggingFace architectures-only config (no model_type).
    let cfg = serde_json::json!({
        "architectures": ["Gemma2ForCausalLM"],
        "hidden_size": HIDDEN,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "vocab_size": VOCAB,
        "intermediate_size": INTER,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");

    let st_logits = SafetensorsToAprConverter::convert(&st_path)
        .expect("load architectures-only gemma2 safetensors")
        .forward(&TOKENS)
        .expect("forward architectures-only gemma2 safetensors");

    let apr_path = dir.join("imported.apr");
    apr_import(
        st_path.to_str().expect("utf8 path"),
        &apr_path,
        ImportOptions::default(),
    )
    .expect("apr_import architectures-only gemma2");

    let apr_v2 = AprV2Model::load(&apr_path).expect("AprV2Model::load");
    assert_eq!(
        apr_v2.metadata().rope_type,
        Some(2),
        "architectures-only Gemma2ForCausalLM must stamp rope_type=2 (NEOX)"
    );
    let apr_v2_logits = apr_v2.forward(&TOKENS).expect("AprV2Model::forward");
    let apr_tr_logits = AprTransformer::from_apr_file(&apr_path)
        .expect("AprTransformer::from_apr_file")
        .forward(&TOKENS)
        .expect("AprTransformer::forward");

    assert!(
        max_abs_diff(&st_logits, &apr_v2_logits) < 1e-4,
        "SafeTensors vs AprV2Model diverged for architectures-only Gemma2ForCausalLM"
    );
    assert!(
        max_abs_diff(&st_logits, &apr_tr_logits) < 1e-4,
        "SafeTensors vs AprTransformer diverged for architectures-only Gemma2ForCausalLM"
    );
    assert!(
        max_abs_diff(&apr_v2_logits, &llama_logits) > 1e-4,
        "architectures-only Gemma2ForCausalLM must diverge from NORM llama"
    );
}
