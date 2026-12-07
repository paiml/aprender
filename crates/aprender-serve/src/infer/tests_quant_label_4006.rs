//! #4006: `quant=` names the transformer body, not the tied lm_head.

use super::{
    body_qtypes, body_quant_label, model_body_qtypes, qtype_to_dtype_str,
    safetensors_dtype_ggml_id, safetensors_quant_label,
};

const Q5_K: u32 = 13;
const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
const IQ2_XXS: u32 = 16;
const IQ3_XXS: u32 = 18;

/// A model under `$HOME/models` (host-local; these tests SKIP when it is absent).
fn home_model(name: &str) -> String {
    format!(
        "{}/models/{name}",
        std::env::var("HOME").unwrap_or_default()
    )
}

/// The ticket's census shape: a Q5_K tied head over an IQ2_XXS-dominated,
/// mixed body. The old label was the head's type.
#[test]
fn a_mixed_ud_body_is_not_labelled_by_its_head() {
    let mut body = vec![IQ2_XXS; 95];
    body.extend(vec![IQ3_XXS; 24]);
    body.extend(vec![Q4_K; 18]);
    let label = body_quant_label(&body, Q5_K);
    assert_ne!(label, "Q5_K", "labelled by the head again");
    assert!(
        label.starts_with("mixed(IQ2_XXS×95,"),
        "dominant first: {label}"
    );
    assert!(
        label.contains("IQ3_XXS×24") && label.contains("Q4_K×18"),
        "{label}"
    );
    assert!(
        label.ends_with("lm_head=Q5_K"),
        "the head is still reported: {label}"
    );
    // The old label, for the record: this is what receipts quoted.
    assert_eq!(qtype_to_dtype_str(Q5_K), "Q5_K");
}

/// A uniform body prints its one type, with the head only when it differs —
/// so an ordinary Q4_K_M file keeps a short label.
#[test]
fn a_uniform_body_prints_one_type() {
    assert_eq!(body_quant_label(&[Q4_K; 7], Q4_K), "Q4_K");
    assert_eq!(body_quant_label(&[Q4_K; 7], Q6_K), "Q4_K lm_head=Q6_K");
    // No body tensors at all: fall back to the head rather than print nothing.
    assert_eq!(body_quant_label(&[], Q6_K), "Q6_K");
    // An id the table does not know is shown as a number, never guessed.
    assert_eq!(body_quant_label(&[9999], 9999), "ggml type 9999");
}

/// The real file the ticket measured (`apr run` printed `quant=Q5_K`). Host-local:
/// it SKIPs loudly when the file is absent, so it is a receipt, not a CI gate —
/// the census test above is the CI gate.
#[test]
fn the_real_qwen35_ud_iq2_xxs_header_is_labelled_iq2_xxs() {
    let path = home_model("Qwen3.5-0.8B-UD-IQ2_XXS.gguf");
    let Ok(file) = std::fs::File::open(&path) else {
        eprintln!("SKIP (not a pass): {path} is absent");
        return;
    };
    // Header only: lazy mmap avoids MAP_POPULATE of the 323 MiB weight body.
    // SAFETY: read-only memory mapping of immutable model file for header parsing.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.expect("mmap gguf");
    let model = crate::gguf::GGUFModel::from_bytes(&mmap).expect("parse gguf header");
    // The head is the tied token_embd (there is no output.weight).
    let head = |n: &str| model.tensors.iter().find(|t| t.name == n).map(|t| t.qtype);
    let lm_head = head("output.weight")
        .or_else(|| head("token_embd.weight"))
        .expect("a head tensor");
    let old = qtype_to_dtype_str(lm_head);
    let new = body_quant_label(&body_qtypes(&model), lm_head);
    eprintln!("RECEIPT #4006: old quant={old}  new quant={new}");
    assert_eq!(
        old, "Q5_K",
        "precondition: the head is the tied Q5_K token_embd"
    );
    assert!(new.starts_with("mixed(IQ2_XXS×"), "{new}");
    assert!(new.contains("lm_head=Q5_K"), "{new}");
}

/// SafeTensors dtypes name the same way GGUF qtypes do; integers are not weights.
#[test]
fn safetensors_dtypes_map_onto_ggml_names() {
    use crate::safetensors::SafetensorsDtype as D;
    let label = |d: D| body_quant_label(&[safetensors_dtype_ggml_id(&d).expect("float")], 0);
    assert_eq!(label(D::BF16), "BF16 lm_head=F32");
    assert_eq!(label(D::F16), "F16 lm_head=F32");
    assert_eq!(label(D::F32), "F32");
    assert_eq!(safetensors_dtype_ggml_id(&D::I32), None);
}

/// Build a compact synthetic APR v2 file whose 2-D body projections and `lm_head`
/// carry `weight_dtype` (e.g. `30` = BF16, `12` = Q4_K), while embeddings and
/// 1-D norms remain F32 (`0`). Keeps unit-test RSS under 1 MiB instead of loading
/// gigabyte host `.apr` checkpoints solely to inspect their loaded tensor dtypes.
fn build_synthetic_apr_with_weight_dtype(weight_dtype: u8) -> Vec<u8> {
    use crate::apr::{HEADER_SIZE, MAGIC};

    const HIDDEN: usize = 256;
    const NUM_LAYERS: usize = 1;
    const NUM_HEADS: usize = 4;
    const NUM_KV_HEADS: usize = 4;
    const VOCAB: usize = 16;
    const INTERMEDIATE: usize = 256;

    let metadata = format!(
        r#"{{
        "architecture": "qwen2",
        "hidden_size": {HIDDEN},
        "num_layers": {NUM_LAYERS},
        "num_heads": {NUM_HEADS},
        "num_kv_heads": {NUM_KV_HEADS},
        "vocab_size": {VOCAB},
        "intermediate_size": {INTERMEDIATE},
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6
    }}"#
    );
    let metadata_bytes = metadata.as_bytes();
    let metadata_padded_size = metadata_bytes.len().div_ceil(64) * 64;

    let weight_bytes = |rows: usize, cols: usize| -> usize {
        match weight_dtype {
            12 => rows * cols.div_ceil(256) * 144, // Q4_K super-blocks
            30 => rows * cols * 2,                 // BF16
            _ => rows * cols * 4,                  // F32
        }
    };

    let tensor_defs: Vec<(&str, u8, Vec<u64>, usize)> = vec![
        (
            "model.embed_tokens.weight",
            0,
            vec![VOCAB as u64, HIDDEN as u64],
            VOCAB * HIDDEN * 4,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            0,
            vec![HIDDEN as u64],
            HIDDEN * 4,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            weight_dtype,
            vec![HIDDEN as u64, HIDDEN as u64],
            weight_bytes(HIDDEN, HIDDEN),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            weight_dtype,
            vec![HIDDEN as u64, HIDDEN as u64],
            weight_bytes(HIDDEN, HIDDEN),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            weight_dtype,
            vec![HIDDEN as u64, HIDDEN as u64],
            weight_bytes(HIDDEN, HIDDEN),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            weight_dtype,
            vec![HIDDEN as u64, HIDDEN as u64],
            weight_bytes(HIDDEN, HIDDEN),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            0,
            vec![HIDDEN as u64],
            HIDDEN * 4,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            weight_dtype,
            vec![INTERMEDIATE as u64, HIDDEN as u64],
            weight_bytes(INTERMEDIATE, HIDDEN),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            weight_dtype,
            vec![INTERMEDIATE as u64, HIDDEN as u64],
            weight_bytes(INTERMEDIATE, HIDDEN),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            weight_dtype,
            vec![HIDDEN as u64, INTERMEDIATE as u64],
            weight_bytes(HIDDEN, INTERMEDIATE),
        ),
        ("model.norm.weight", 0, vec![HIDDEN as u64], HIDDEN * 4),
        (
            "lm_head.weight",
            weight_dtype,
            vec![VOCAB as u64, HIDDEN as u64],
            weight_bytes(VOCAB, HIDDEN),
        ),
    ];

    let mut tensor_index = Vec::new();
    let mut current_offset = 0u64;
    for (name, dtype, shape, byte_size) in &tensor_defs {
        tensor_index.extend_from_slice(&(name.len() as u16).to_le_bytes());
        tensor_index.extend_from_slice(name.as_bytes());
        tensor_index.push(*dtype);
        tensor_index.push(shape.len() as u8);
        for &dim in shape {
            tensor_index.extend_from_slice(&dim.to_le_bytes());
        }
        tensor_index.extend_from_slice(&current_offset.to_le_bytes());
        tensor_index.extend_from_slice(&(*byte_size as u64).to_le_bytes());
        current_offset += *byte_size as u64;
    }

    let tensor_index_offset = HEADER_SIZE as u64 + metadata_padded_size as u64;
    let data_offset = tensor_index_offset + tensor_index.len() as u64;
    let total_size = data_offset as usize + current_offset as usize;
    let mut data = vec![0u8; total_size];

    data[0..4].copy_from_slice(&MAGIC);
    data[4] = 2;
    data[5] = 0;
    data[8..12].copy_from_slice(&(tensor_defs.len() as u32).to_le_bytes());
    data[12..20].copy_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
    data[20..24].copy_from_slice(&(metadata_bytes.len() as u32).to_le_bytes());
    data[24..32].copy_from_slice(&tensor_index_offset.to_le_bytes());
    data[32..40].copy_from_slice(&data_offset.to_le_bytes());
    data[HEADER_SIZE..HEADER_SIZE + metadata_bytes.len()].copy_from_slice(metadata_bytes);
    let idx_start = tensor_index_offset as usize;
    data[idx_start..idx_start + tensor_index.len()].copy_from_slice(&tensor_index);
    data
}

/// The #4006 follow-up must-RED: `apr run x.apr --no-gpu -v` printed the
/// hardcoded `quant=Q4_K (OwnedQuantizedModel CPU)` for a BF16 `.apr`. The label is
/// now the loaded layers' census; the Q4_K file is the positive control, so
/// "never Q4_K" cannot pass by printing nothing.
#[test]
fn a_bf16_apr_is_not_labelled_q4k_and_a_q4k_apr_is() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, dtype, want, must_not) in [
        ("synthetic-bf16.apr", 30u8, "BF16", Some("Q4_K")),
        ("synthetic-q4k.apr", 12u8, "Q4_K", None),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, build_synthetic_apr_with_weight_dtype(dtype))
            .expect("write synthetic apr");
        let mapped = crate::apr::MappedAprModel::from_path(&path).expect("map synthetic apr");
        let model = crate::gguf::OwnedQuantizedModel::from_apr(&mapped).expect("load apr");
        let label = body_quant_label(&model_body_qtypes(&model), model.lm_head_weight.qtype);
        eprintln!("RECEIPT #4006 apr: {} -> quant={label}", path.display());
        assert!(label.starts_with(want), "{}: {label}", path.display());
        if let Some(bad) = must_not {
            assert!(!label.contains(bad), "{}: {label}", path.display());
        }
    }
}

/// The SafeTensors CUDA path printed `quant=F16/BF16` — an either/or guess. Host-local.
#[test]
fn a_safetensors_label_is_read_from_its_header() {
    let path = home_model("qwen2.5-coder-1.5b-instruct.safetensors");
    let path = std::path::Path::new(&path);
    if !path.exists() {
        eprintln!("SKIP (not a pass): {} is absent", path.display());
        return;
    }
    let label = safetensors_quant_label(path);
    eprintln!("RECEIPT #4006 safetensors: quant={label}");
    assert!(
        !label.contains('/'),
        "an either/or is not a measurement: {label}"
    );
    assert!(!label.starts_with("unknown"), "{label}");
}
