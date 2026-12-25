use super::{validate_apr_q4k_lm_head, AprQ4kLmHeadPolicy};
use crate::apr::{AprV2Model, HEADER_SIZE, MAGIC};

type TensorDef<'a> = (&'static str, u8, Vec<u64>, &'a [u8]);

fn tensor_entry(name: &str, dtype: u8, shape: &[u64], offset: u64, size: u64) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(name.as_bytes());
    data.push(dtype);
    data.push(shape.len() as u8);
    for &dim in shape {
        data.extend_from_slice(&dim.to_le_bytes());
    }
    data.extend_from_slice(&offset.to_le_bytes());
    data.extend_from_slice(&size.to_le_bytes());
    data
}

fn build_synthetic_apr(
    vocab: usize,
    hidden: usize,
    tie_word_embeddings: Option<bool>,
    tensor_defs: &[TensorDef<'_>],
) -> AprV2Model {
    let tie_field = match tie_word_embeddings {
        Some(true) => r#","tie_word_embeddings":true"#,
        Some(false) => r#","tie_word_embeddings":false"#,
        None => "",
    };
    let metadata = format!(
        r#"{{"architecture":"qwen2","hidden_size":{hidden},"num_layers":1,"num_heads":2,"num_kv_heads":2,"vocab_size":{vocab},"intermediate_size":16,"max_position_embeddings":128,"rms_norm_eps":1e-6{tie_field}}}"#
    );
    let metadata_bytes = metadata.as_bytes();
    let metadata_padded = metadata_bytes.len().div_ceil(64) * 64;

    let mut entries = Vec::new();
    let mut offset = 0u64;
    for (name, dtype, shape, payload) in tensor_defs {
        entries.push(tensor_entry(
            name,
            *dtype,
            shape,
            offset,
            payload.len() as u64,
        ));
        offset += payload.len() as u64;
    }
    let tensor_index: Vec<u8> = entries.into_iter().flatten().collect();
    let tensor_index_offset = HEADER_SIZE as u64 + metadata_padded as u64;
    let data_offset = tensor_index_offset + tensor_index.len() as u64;
    let total_size = data_offset as usize + offset as usize;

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

    let mut cursor = data_offset as usize;
    for (_, _, _, payload) in tensor_defs {
        data[cursor..cursor + payload.len()].copy_from_slice(payload);
        cursor += payload.len();
    }

    AprV2Model::from_bytes(data).expect("valid synthetic APR v2 model")
}

#[test]
fn untied_f32_lm_head_refused_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Fu8; vocab * hidden * 4];
    let head = vec![0x40u8; vocab * hidden * 4];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        Some(false),
        &[
            (
                "model.embed_tokens.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &emb,
            ),
            (
                "lm_head.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &head,
            ),
        ],
    );
    let err = validate_apr_q4k_lm_head(&model)
        .expect_err("untied non-quantized lm_head.weight must be refused on apr_q4k path");
    let msg = err.to_string();
    assert!(
        msg.contains("lm_head.weight"),
        "error must name tensor: {msg}"
    );
    assert!(
        msg.contains("embedding_weight"),
        "error must explain refusal: {msg}"
    );
    assert!(
        msg.contains("apr convert"),
        "error must name apr convert way out: {msg}"
    );
}

#[test]
fn untied_f32_output_weight_alias_refused_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Fu8; vocab * hidden * 4];
    let head = vec![0x40u8; vocab * hidden * 4];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        Some(false),
        &[
            (
                "token_embd.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &emb,
            ),
            ("output.weight", 0, vec![vocab as u64, hidden as u64], &head),
        ],
    );
    let err = validate_apr_q4k_lm_head(&model)
        .expect_err("untied non-quantized output.weight must be refused on apr_q4k path");
    let msg = err.to_string();
    assert!(
        msg.contains("output.weight"),
        "error must name tensor: {msg}"
    );
    assert!(
        msg.contains("embedding_weight"),
        "error must explain refusal: {msg}"
    );
    assert!(
        msg.contains("apr convert"),
        "error must name apr convert way out: {msg}"
    );
}

#[test]
fn untied_f16_lm_head_refused_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Cu8; vocab * hidden * 2];
    let head = vec![0x40u8; vocab * hidden * 2];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        Some(false),
        &[
            (
                "model.embed_tokens.weight",
                1,
                vec![vocab as u64, hidden as u64],
                &emb,
            ),
            (
                "lm_head.weight",
                1,
                vec![vocab as u64, hidden as u64],
                &head,
            ),
        ],
    );
    let err = validate_apr_q4k_lm_head(&model)
        .expect_err("untied F16 lm_head.weight must be refused on apr_q4k path");
    assert!(err.to_string().contains("lm_head.weight"), "error: {err}");
}

#[test]
fn tied_byte_equal_f32_lm_head_copy_accepted_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let shared = vec![0x3Fu8; vocab * hidden * 4];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        None,
        &[
            (
                "model.embed_tokens.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &shared,
            ),
            (
                "lm_head.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &shared,
            ),
        ],
    );
    assert_eq!(
        validate_apr_q4k_lm_head(&model).expect("byte-equal F32 copy must pass as tied"),
        AprQ4kLmHeadPolicy::TiedEmbeddings
    );
}

#[test]
fn tied_byte_equal_f16_lm_head_copy_accepted_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let shared = vec![0x3Cu8; vocab * hidden * 2];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        None,
        &[
            (
                "model.embed_tokens.weight",
                1,
                vec![vocab as u64, hidden as u64],
                &shared,
            ),
            (
                "lm_head.weight",
                1,
                vec![vocab as u64, hidden as u64],
                &shared,
            ),
        ],
    );
    assert_eq!(
        validate_apr_q4k_lm_head(&model).expect("byte-equal F16 copy must pass as tied"),
        AprQ4kLmHeadPolicy::TiedEmbeddings
    );
}

#[test]
fn tied_model_without_lm_head_accepted_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Fu8; vocab * hidden * 4];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        None,
        &[(
            "model.embed_tokens.weight",
            0,
            vec![vocab as u64, hidden as u64],
            &emb,
        )],
    );
    assert_eq!(
        validate_apr_q4k_lm_head(&model).expect("tied model without lm_head.weight is allowed"),
        AprQ4kLmHeadPolicy::TiedEmbeddings
    );
}

#[test]
fn zero_byte_lm_head_accepted_as_tied_without_metadata() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Fu8; vocab * hidden * 4];
    for tie_flag in [None, Some(true)] {
        let model = build_synthetic_apr(
            vocab,
            hidden,
            tie_flag,
            &[
                (
                    "model.embed_tokens.weight",
                    0,
                    vec![vocab as u64, hidden as u64],
                    &emb,
                ),
                ("lm_head.weight", 0, vec![vocab as u64, hidden as u64], &[]),
            ],
        );
        assert_eq!(
            validate_apr_q4k_lm_head(&model)
                .expect("0-byte tied lm_head placeholder must pass as TiedEmbeddings"),
            AprQ4kLmHeadPolicy::TiedEmbeddings
        );
    }
    let untied_empty = build_synthetic_apr(
        vocab,
        hidden,
        Some(false),
        &[
            (
                "model.embed_tokens.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &emb,
            ),
            ("lm_head.weight", 0, vec![vocab as u64, hidden as u64], &[]),
        ],
    );
    let err = validate_apr_q4k_lm_head(&untied_empty)
        .expect_err("0-byte lm_head with tie_word_embeddings=false must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("tie_word_embeddings=false") && msg.contains("lm_head.weight"),
        "error must name tensor and tie_word_embeddings=false: {msg}"
    );
}

#[test]
fn untied_q4k_lm_head_accepted_in_apr_q4k() {
    let (vocab, hidden) = (8usize, 4usize);
    let emb = vec![0x3Fu8; vocab * hidden * 4];
    let q4k = vec![0x11u8; 144];
    let model = build_synthetic_apr(
        vocab,
        hidden,
        Some(false),
        &[
            (
                "model.embed_tokens.weight",
                0,
                vec![vocab as u64, hidden as u64],
                &emb,
            ),
            (
                "lm_head.weight",
                12,
                vec![vocab as u64, hidden as u64],
                &q4k,
            ),
        ],
    );
    assert_eq!(
        validate_apr_q4k_lm_head(&model).expect("quantized Q4_K lm_head.weight must be accepted"),
        AprQ4kLmHeadPolicy::QuantizedLmHead
    );
}
