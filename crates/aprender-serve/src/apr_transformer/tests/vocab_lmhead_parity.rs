//! G6 Vocab / `lm_head` dimension alignment tests for `AprTransformer::from_apr_bytes`.

use crate::apr_transformer::AprTransformer;

const MAGIC: [u8; 4] = [0x41, 0x50, 0x52, 0x00];
const HEADER_SIZE: usize = 64;
const DTYPE_F32: u8 = 0;

struct TensorDef {
    name: String,
    dtype: u8,
    dims: Vec<u64>,
    data: Vec<u8>,
}

fn build_apr_v2(metadata_json: &str, tensors: &[TensorDef]) -> Vec<u8> {
    let metadata_bytes = metadata_json.as_bytes();
    let metadata_padded_size = metadata_bytes.len().div_ceil(64) * 64;

    let mut index_bytes = Vec::new();
    let mut current_offset = 0u64;
    for t in tensors {
        index_bytes.extend_from_slice(&(t.name.len() as u16).to_le_bytes());
        index_bytes.extend_from_slice(t.name.as_bytes());
        index_bytes.push(t.dtype);
        index_bytes.push(t.dims.len() as u8);
        for &dim in &t.dims {
            index_bytes.extend_from_slice(&dim.to_le_bytes());
        }
        index_bytes.extend_from_slice(&current_offset.to_le_bytes());
        index_bytes.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
        current_offset += t.data.len() as u64;
    }

    let tensor_index_offset = HEADER_SIZE as u64 + metadata_padded_size as u64;
    let data_offset = tensor_index_offset + index_bytes.len() as u64;
    let total_data_size: usize = tensors.iter().map(|t| t.data.len()).sum();
    let mut buf = vec![0u8; data_offset as usize + total_data_size];

    buf[0..4].copy_from_slice(&MAGIC);
    buf[4] = 2;
    buf[8..12].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
    buf[12..20].copy_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
    buf[20..24].copy_from_slice(&(metadata_bytes.len() as u32).to_le_bytes());
    buf[24..32].copy_from_slice(&tensor_index_offset.to_le_bytes());
    buf[32..40].copy_from_slice(&data_offset.to_le_bytes());
    buf[HEADER_SIZE..HEADER_SIZE + metadata_bytes.len()].copy_from_slice(metadata_bytes);

    let idx_start = tensor_index_offset as usize;
    buf[idx_start..idx_start + index_bytes.len()].copy_from_slice(&index_bytes);

    let mut pos = data_offset as usize;
    for t in tensors {
        buf[pos..pos + t.data.len()].copy_from_slice(&t.data);
        pos += t.data.len();
    }
    buf
}

fn make_f32_data(num_elements: usize, value: f32) -> Vec<u8> {
    let mut data = Vec::with_capacity(num_elements * 4);
    for i in 0..num_elements {
        let v = value + ((i % 13) as f32) * 0.001;
        data.extend_from_slice(&v.to_le_bytes());
    }
    data
}

fn vocab_json_array(count: usize) -> String {
    let quoted: Vec<String> = (0..count).map(|i| format!("\"tok_{i}\"")).collect();
    format!("[{}]", quoted.join(","))
}

fn base_tensors(embed_vocab: usize, lm_head_vocab: usize, hidden: usize) -> Vec<TensorDef> {
    let intermediate = hidden * 2;
    vec![
        TensorDef {
            name: "model.embed_tokens.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![embed_vocab as u64, hidden as u64],
            data: make_f32_data(embed_vocab * hidden, 0.05),
        },
        TensorDef {
            name: "model.layers.0.input_layernorm.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64],
            data: make_f32_data(hidden, 1.0),
        },
        TensorDef {
            name: "model.layers.0.self_attn.q_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64, hidden as u64],
            data: make_f32_data(hidden * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.self_attn.k_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64, hidden as u64],
            data: make_f32_data(hidden * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.self_attn.v_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64, hidden as u64],
            data: make_f32_data(hidden * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.self_attn.o_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64, hidden as u64],
            data: make_f32_data(hidden * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.post_attention_layernorm.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64],
            data: make_f32_data(hidden, 1.0),
        },
        TensorDef {
            name: "model.layers.0.mlp.gate_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![intermediate as u64, hidden as u64],
            data: make_f32_data(intermediate * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.mlp.up_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![intermediate as u64, hidden as u64],
            data: make_f32_data(intermediate * hidden, 0.02),
        },
        TensorDef {
            name: "model.layers.0.mlp.down_proj.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64, intermediate as u64],
            data: make_f32_data(hidden * intermediate, 0.02),
        },
        TensorDef {
            name: "model.norm.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![hidden as u64],
            data: make_f32_data(hidden, 1.0),
        },
        TensorDef {
            name: "lm_head.weight".into(),
            dtype: DTYPE_F32,
            dims: vec![lm_head_vocab as u64, hidden as u64],
            data: make_f32_data(lm_head_vocab * hidden, 0.03),
        },
    ]
}

#[test]
fn from_apr_bytes_preserves_padded_lm_head_and_qwen4_text_config() {
    let vocab = 32;
    let tok_len = 20;
    let hidden = 16;
    let tok_arr = vocab_json_array(tok_len);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hf_model_type": "qwen4_exp",
            "text_config": {{
                "hidden_size": {hidden},
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": {vocab},
                "intermediate_size": 32,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0
            }},
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    let data = build_apr_v2(&meta, &base_tensors(vocab, vocab, hidden));
    let apr = AprTransformer::from_apr_bytes(&data)
        .expect("padded lm_head with qwen4 text_config must load");
    assert_eq!(apr.config.vocab_size, vocab);
    assert_eq!(apr.config.hidden_dim, hidden);
    assert_eq!(apr.lm_head_f32().len(), vocab * hidden);
    let logits = apr.forward(&[1, 2]).expect("forward with padded lm_head");
    assert_eq!(logits.len(), vocab);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "logits must be finite"
    );
}

#[test]
fn from_apr_bytes_rejects_tokenizer_exceeding_lm_head_vocab() {
    let vocab = 16;
    let hidden = 8;
    let tok_arr = vocab_json_array(20);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    let data = build_apr_v2(&meta, &base_tensors(vocab, vocab, hidden));
    let err = AprTransformer::from_apr_bytes(&data)
        .expect_err("tokenizer.vocabulary (20) > lm_head_vocab (16) must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("vocab") || msg.contains("tokenizer"),
        "unexpected error: {msg}"
    );
}

#[test]
fn from_apr_bytes_rejects_truncated_lm_head_weight() {
    let vocab = 16;
    let hidden = 8;
    let tok_arr = vocab_json_array(12);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    let data = build_apr_v2(&meta, &base_tensors(vocab, 8, hidden));
    let err = AprTransformer::from_apr_bytes(&data)
        .expect_err("truncated lm_head.weight (8 vs 16) must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("LM head") || msg.contains("vocab") || msg.contains("dims"),
        "unexpected error: {msg}"
    );
}

#[test]
fn from_apr_bytes_rejects_truncated_embedding_weight() {
    let vocab = 16;
    let hidden = 8;
    let tok_arr = vocab_json_array(12);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    let data = build_apr_v2(&meta, &base_tensors(8, vocab, hidden));
    let err = AprTransformer::from_apr_bytes(&data)
        .expect_err("truncated embed_tokens.weight (8 vs 16) must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("Embedding") || msg.contains("vocab") || msg.contains("dims"),
        "unexpected error: {msg}"
    );
}

#[test]
fn from_apr_bytes_rejects_present_zero_byte_lm_head_g6() {
    let vocab = 16;
    let hidden = 8;
    let tok_arr = vocab_json_array(12);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    let mut tensors = base_tensors(vocab, vocab, hidden);
    let lm = tensors.last_mut().expect("lm_head");
    lm.dims = vec![8, 8];
    lm.data.clear();
    let data = build_apr_v2(&meta, &tensors);
    let err = AprTransformer::from_apr_bytes(&data)
        .expect_err("present 0-byte lm_head.weight must fail closed instead of zero logits");
    assert!(err.to_string().contains("LM head len 0"), "got: {err}");
}

#[test]
fn from_apr_bytes_rejects_non_2d_lm_head_dims_g6() {
    let vocab = 16;
    let hidden = 8;
    let tok_arr = vocab_json_array(12);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );
    for bad_dims in [vec![2, 8, 8], vec![128]] {
        let mut tensors = base_tensors(vocab, vocab, hidden);
        tensors.last_mut().expect("lm_head").dims = bad_dims.clone();
        let data = build_apr_v2(&meta, &tensors);
        let err = AprTransformer::from_apr_bytes(&data)
            .expect_err("non-2D lm_head.weight dims must fail closed");
        assert!(err.to_string().contains("dims"), "dims={bad_dims:?}, got: {err}");
    }
}

#[test]
fn apr_v2_model_matches_owned_quantized_on_tied_zero_byte_lm_head() {
    use crate::apr::{AprV2Model, MappedAprModel};
    use crate::gguf::OwnedQuantizedModel;

    let vocab = 16usize;
    let hidden = 8usize;
    let tok_arr = vocab_json_array(vocab);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );

    let mut tensors = base_tensors(vocab, vocab, hidden);
    let embed_vals: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32) - 64.0) * 0.01 + 0.05)
        .collect();
    let max_abs = embed_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = max_abs / 127.0;
    let mut q8_bytes = Vec::with_capacity(4 + embed_vals.len());
    q8_bytes.extend_from_slice(&scale.to_le_bytes());
    for &v in &embed_vals {
        q8_bytes.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
    }
    let embed = tensors
        .iter_mut()
        .find(|t| t.name == "model.embed_tokens.weight")
        .expect("embed");
    embed.dtype = 129; // AprQ8
    embed.data = q8_bytes;

    let lm = tensors.last_mut().expect("lm_head");
    lm.dims = vec![vocab as u64, hidden as u64];
    lm.dtype = DTYPE_F32;
    lm.data.clear();

    let data = build_apr_v2(&meta, &tensors);

    // 1. AprV2Model::forward (used by `apr check`) must resolve tied lm_head and
    // produce finite, non-zero logits matching OwnedQuantizedModel::forward.
    let v2 = AprV2Model::from_bytes(data.clone()).expect("AprV2Model::from_bytes");
    let v2_logits = v2.forward(&[0]).expect("AprV2Model::forward");
    assert_eq!(v2_logits.len(), vocab);
    assert!(
        v2_logits.iter().any(|&v| v != 0.0),
        "AprV2Model::forward must not return all-zero logits on tied placeholder"
    );

    let tmp = tempfile::NamedTempFile::new().expect("temp apr");
    std::fs::write(tmp.path(), &data).expect("write temp apr");
    let mapped = MappedAprModel::from_path(tmp.path()).expect("map apr");
    let packed = OwnedQuantizedModel::from_apr(&mapped).expect("OwnedQuantizedModel::from_apr");
    let packed_logits = packed.forward(&[0]).expect("OwnedQuantizedModel::forward");
    assert_eq!(v2_logits.len(), packed_logits.len());
    let max_diff = v2_logits
        .iter()
        .zip(&packed_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "AprV2Model vs OwnedQuantizedModel logit mismatch: max_diff={max_diff}"
    );

    // 2. Corrupted 0-byte non-tied tensor must fail closed by name.
    let mut bad = base_tensors(vocab, vocab, hidden);
    bad.iter_mut()
        .find(|t| t.name == "model.norm.weight")
        .expect("norm")
        .data
        .clear();
    let bad_v2 = AprV2Model::from_bytes(build_apr_v2(&meta, &bad)).expect("parse bad");
    let err = bad_v2
        .get_tensor_f32("model.norm.weight")
        .expect_err("0-byte non-tied norm tensor must fail closed");
    assert!(
        err.to_string().contains("model.norm.weight"),
        "expected tensor name in error, got: {err}"
    );
}


#[test]
fn from_apr_bytes_loads_q8_embed_and_zero_byte_tied_lm_head() {
    use crate::apr::MappedAprModel;
    use crate::gguf::OwnedQuantizedModel;

    let vocab = 16usize;
    let hidden = 8usize;
    let tok_arr = vocab_json_array(vocab);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );

    let mut tensors = base_tensors(vocab, vocab, hidden);
    // Pack model.embed_tokens.weight as AprQ8 (dtype=129: [f32 scale] + [i8 x N]).
    let embed_vals: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32) - 64.0) * 0.01)
        .collect();
    let max_abs = embed_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = max_abs / 127.0;
    let mut q8_bytes = Vec::with_capacity(4 + embed_vals.len());
    q8_bytes.extend_from_slice(&scale.to_le_bytes());
    for &v in &embed_vals {
        q8_bytes.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
    }
    let embed = tensors
        .iter_mut()
        .find(|t| t.name == "model.embed_tokens.weight")
        .expect("embed tensor");
    embed.dtype = 129; // TensorDType::AprQ8
    embed.data = q8_bytes;

    // Tied lm_head.weight as shaped 0-byte F32 placeholder [vocab, hidden].
    let lm = tensors.last_mut().expect("lm_head");
    lm.dims = vec![vocab as u64, hidden as u64];
    lm.dtype = DTYPE_F32;
    lm.data.clear();

    let data = build_apr_v2(&meta, &tensors);

    // 1. Expanded loader (AprTransformer::from_apr_bytes / apr eval)
    let transformer = AprTransformer::from_apr_bytes(&data)
        .expect("AprTransformer must load AprQ8 embed + 0-byte tied lm_head");
    assert!(transformer.lm_head_tied, "lm_head must be marked tied");
    assert_eq!(transformer.token_embedding.len(), vocab * hidden);
    let max_err = transformer
        .token_embedding
        .iter()
        .zip(&embed_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= scale, "AprQ8 dequant err {max_err} > scale {scale}");
    let logits = transformer.forward(&[0]).expect("expanded forward");
    assert_eq!(logits.len(), vocab);
    assert!(logits.iter().all(|v| v.is_finite()), "expanded logits finite");

    // 2. Packed loader (OwnedQuantizedModel::from_apr / apr run / WASM packed)
    let tmp = tempfile::NamedTempFile::new().expect("temp apr");
    std::fs::write(tmp.path(), &data).expect("write temp apr");
    let mapped = MappedAprModel::from_path(tmp.path()).expect("map apr");
    let mut packed = OwnedQuantizedModel::from_apr(&mapped)
        .expect("OwnedQuantizedModel must load AprQ8 embed + 0-byte tied lm_head");
    let packed_logits = packed.forward(&[0]).expect("packed forward");
    assert_eq!(packed_logits.len(), vocab);
    assert!(
        packed_logits.iter().all(|v| v.is_finite()),
        "packed logits finite"
    );

    // 2b. GPU load-time materialization (CPU-only test, needs no card):
    // Tied APR Q4K inherits APR_TYPE_Q8 (129) for lm_head, which CUDA cannot run.
    // Materializing once as F32 clears the GPU quant gate (has_gpu_unsupported_quant
    // / first_gpu_unsupported_quant) and preserves logits.
    assert_eq!(packed.lm_head_weight.qtype, crate::gguf::APR_TYPE_Q8);
    assert!(
        packed.has_gpu_unsupported_quant(),
        "without materialize_aprq8_lm_head_for_gpu, tied AprQ8 head must fail GPU quant gate"
    );
    assert_eq!(
        packed.first_gpu_unsupported_quant(),
        Some(crate::gguf::APR_TYPE_Q8)
    );
    packed.materialize_aprq8_lm_head_for_gpu();
    assert_eq!(packed.lm_head_weight.qtype, crate::gguf::GGUF_TYPE_F32);
    assert!(
        !packed.has_gpu_unsupported_quant(),
        "after materialize_aprq8_lm_head_for_gpu, GPU quant gate must accept tied Q4K model"
    );
    assert_eq!(packed.first_gpu_unsupported_quant(), None);
    let gpu_f32_logits = packed.forward(&[0]).expect("f32 lm_head forward");
    let gpu_diff = packed_logits
        .iter()
        .zip(&gpu_f32_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gpu_diff < 1e-4,
        "F32 materialized lm_head must match AprQ8 logits (diff={gpu_diff})"
    );

    // 2c. Verify EVERY GPU quant-gate caller materializes AprQ8 lm_head BEFORE asking
    // (including both batch_cuda_first and init_batch_model in src/infer/batch.rs).
    for (file, gate_call, expected_hits) in [
        (
            "src/infer/gguf_gpu_generate.rs",
            "apr_cuda_decline_notice(&model)",
            1usize,
        ),
        (
            "src/cli/apr_inference.rs",
            "model.has_gpu_unsupported_quant()",
            1usize,
        ),
        (
            "src/cli/mod_server_commands.rs",
            "if model.has_gpu_unsupported_quant()",
            1usize,
        ),
        ("src/infer/batch.rs", "model_has_legacy_quant(&model)", 2usize),
    ] {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file),
        )
        .expect(file);
        let prod = src.split("#[cfg(test)]").next().unwrap_or(&src);
        let gate_hits: Vec<usize> = prod.match_indices(gate_call).map(|(idx, _)| idx).collect();
        assert_eq!(
            gate_hits.len(),
            expected_hits,
            "{file}: expected {expected_hits} occurrences of {gate_call}, found {}",
            gate_hits.len()
        );
        let mut prev_end = 0usize;
        for gate_pos in gate_hits {
            let window = &prod[prev_end..gate_pos];
            assert!(
                window.contains("materialize_aprq8_lm_head_for_gpu()"),
                "{file}: materialize_aprq8_lm_head_for_gpu() must run before {gate_call} at byte {gate_pos}"
            );
            prev_end = gate_pos + gate_call.len();
        }
    }

    // 2d. Batch paths must guard materialize_aprq8_lm_head_for_gpu() behind a card
    // availability check so CPU-only hosts never expand lm_head to 4x F32 for nothing.
    let batch_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/infer/batch.rs"),
    )
    .expect("src/infer/batch.rs");
    let mat_hits: Vec<usize> = batch_src
        .match_indices("materialize_aprq8_lm_head_for_gpu()")
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(mat_hits.len(), 2, "batch.rs must have 2 materialize sites");
    let mut prev_mat = 0usize;
    for (mat_pos, guard) in mat_hits
        .into_iter()
        .zip(["OwnedQuantizedModelCuda::is_available()", "GpuDevice::is_available()"])
    {
        let window = &batch_src[prev_mat..mat_pos];
        assert!(
            window.contains(guard),
            "src/infer/batch.rs: materialize_aprq8_lm_head_for_gpu() at byte {mat_pos} must be guarded by {guard}"
        );
        prev_mat = mat_pos + "materialize_aprq8_lm_head_for_gpu()".len();
    }

    // 3. GPU Q4K adapter route (`gpu/adapters/apr_q4k.rs` Pass 3 & Step 4):
    // `AprQ8` ("q8") is skipped by Pass 1/Pass 3 quantized upload (`dtype_to_ggml_qtype` is None),
    // and 0-byte `lm_head.weight` is not quantized, so Step 4 takes the tied CPU `f32_matmul`
    // fallback using `AprV2Model::get_tensor_f32("model.embed_tokens.weight")`.
    let v2 = crate::apr::AprV2Model::from_bytes(data).expect("AprV2Model::from_bytes");
    let v2_embed = v2
        .get_tensor("model.embed_tokens.weight")
        .expect("v2 embed entry");
    assert_eq!(crate::apr::dequant::dtype_to_ggml_qtype(&v2_embed.dtype), None);
    let v2_lm = v2.get_tensor("lm_head.weight").expect("v2 lm_head entry");
    assert_eq!(v2_lm.size, 0);
    let embed_f32 = v2
        .get_tensor_f32("model.embed_tokens.weight")
        .expect("AprV2Model::get_tensor_f32 must dequantize AprQ8");
    assert_eq!(embed_f32.len(), vocab * hidden);
    #[cfg(all(feature = "gpu", feature = "cuda"))]
    {
        let final_normed = vec![0.25f32; hidden];
        let gpu_step4_logits =
            crate::gpu::adapters::apr_q4k::f32_matmul(&embed_f32, &final_normed, vocab, hidden);
        assert_eq!(gpu_step4_logits.len(), vocab);
        assert!(
            gpu_step4_logits.iter().all(|v| v.is_finite()),
            "GPU Step 4 tied f32_matmul logits must be finite"
        );
    }
}

#[test]
fn from_apr_bytes_rejects_empty_non_tied_tensor_by_name() {
    let vocab = 16usize;
    let hidden = 8usize;
    let tok_arr = vocab_json_array(vocab);
    let meta = format!(
        r#"{{
            "architecture": "qwen2",
            "hidden_size": {hidden},
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": {vocab},
            "intermediate_size": 16,
            "max_position_embeddings": 64,
            "tokenizer.vocabulary": {tok_arr}
        }}"#
    );

    // Case 1: empty embed_tokens.weight (not a tied head) must fail closed by name.
    let mut tensors = base_tensors(vocab, vocab, hidden);
    let embed = tensors
        .iter_mut()
        .find(|t| t.name == "model.embed_tokens.weight")
        .expect("embed tensor");
    embed.data.clear();
    let data = build_apr_v2(&meta, &tensors);
    let err = AprTransformer::from_apr_bytes(&data)
        .expect_err("empty non-tied embed_tokens.weight must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("Embedding") || msg.contains("embed_tokens"),
        "expected embedding refusal naming tensor, got: {msg}"
    );
}
