//! SP-13 (#6570): `/api/tags` names the quantization the file carries, and `/health`
//! names the backend the state serves from, on every dense GGUF route.
//!
//! FALSIFY-SP077-007 compares `details.quantization_level` by VALUE, so a key that is
//! present but `null` scores RED. The batched-GPU route (`--gpu --batch`) built its
//! state from the cached model and vocab alone and served exactly that `null`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use serde_json::Value;

/// Every dimension is one Q4_K super-block wide (256), so no shape is ambiguous
/// about GGML dim order.
const DIM: usize = 256;
const Q4K_ROW_BYTES: usize = 144;
const Q6K_ROW_BYTES: usize = 210;

/// A one-layer llama whose every projection is Q4_K, written by aprender's own GGUF
/// writer: the dense loader accepts it, and the modal projection qtype is `Q4_K`.
/// The tensors named in `q6k` are Q6_K instead.
fn tiny_q4k_llama(q6k: &[&str]) -> Vec<u8> {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

    let f32_tensor = |name: &str, shape: Vec<u64>| {
        let n: u64 = shape.iter().product();
        GgufTensor {
            name: name.to_string(),
            shape,
            dtype: GgmlType::F32,
            data: 1.0f32.to_le_bytes().repeat(n as usize),
        }
    };
    let quantized = |name: &str| {
        let (dtype, row) = if q6k.contains(&name) {
            (GgmlType::Q6K, Q6K_ROW_BYTES)
        } else {
            (GgmlType::Q4K, Q4K_ROW_BYTES)
        };
        GgufTensor {
            name: format!("blk.0.{name}.weight"),
            shape: vec![DIM as u64, DIM as u64],
            dtype,
            data: vec![0u8; DIM * row],
        }
    };
    let mut tensors = vec![
        f32_tensor("token_embd.weight", vec![DIM as u64, DIM as u64]),
        f32_tensor("blk.0.attn_norm.weight", vec![DIM as u64]),
        f32_tensor("blk.0.ffn_norm.weight", vec![DIM as u64]),
        f32_tensor("output_norm.weight", vec![DIM as u64]),
    ];
    for p in [
        "attn_q", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_down", "ffn_gate",
    ] {
        tensors.push(quantized(p));
    }
    let u32_key = |k: &str, v: u32| (format!("llama.{k}"), GgufValue::Uint32(v));
    let metadata = vec![
        (
            "general.architecture".to_string(),
            GgufValue::String("llama".to_string()),
        ),
        u32_key("embedding_length", DIM as u32),
        u32_key("block_count", 1),
        u32_key("attention.head_count", 1),
        u32_key("attention.head_count_kv", 1),
        u32_key("context_length", 256),
        u32_key("feed_forward_length", DIM as u32),
        (
            "llama.rope.freq_base".to_string(),
            GgufValue::Float32(10_000.0),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon".to_string(),
            GgufValue::Float32(1e-5),
        ),
    ];
    let mut bytes = Vec::new();
    export_tensors_to_gguf(&mut bytes, &tensors, &metadata).expect("write GGUF");
    bytes
}

pub(super) struct Fixture {
    _file: tempfile::NamedTempFile,
    pub(super) mapped: std::sync::Arc<realizar::gguf::MappedGGUFModel>,
    pub(super) config: ServerConfig,
    pub(super) vocab: Vec<String>,
}

pub(super) fn fixture() -> Fixture {
    fixture_with(&[])
}

fn fixture_with(q6k: &[&str]) -> Fixture {
    let file = tempfile::NamedTempFile::with_suffix(".gguf").expect("temp file");
    std::fs::write(file.path(), tiny_q4k_llama(q6k)).expect("write");
    let mapped = std::sync::Arc::new(
        realizar::gguf::MappedGGUFModel::from_path(file.path()).expect("map the GGUF"),
    );
    let config = ServerConfig {
        model_path: Some(file.path().to_path_buf()),
        no_gpu: true,
        ..ServerConfig::default()
    };
    let mut vocab = vec!["<unk>".to_string()];
    vocab.extend((1..DIM).map(|i| format!("t{i}")));
    Fixture {
        _file: file,
        mapped,
        config,
        vocab,
    }
}

impl Fixture {
    pub(super) fn owned_model(&self) -> realizar::gguf::OwnedQuantizedModel {
        build_serve_model(&self.mapped).expect("the dense loader accepts the fixture")
    }
}

/// GET each `uri` from the real GGUF router over `state`, auth disabled.
fn get_all(state: realizar::api::AppState, config: &ServerConfig, uris: &[&str]) -> Vec<Value> {
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    let router =
        build_gguf_router(state, config, super::super::auth::AuthGate::disabled()).into_router();
    tokio::runtime::Runtime::new()
        .expect("runtime")
        .block_on(async {
            let mut out = Vec::new();
            for uri in uris {
                let req = Request::builder().uri(*uri).body(Body::empty()).expect("request");
                let resp = router.clone().oneshot(req).await.expect("route");
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                    .await
                    .expect("body");
                out.push(serde_json::from_slice(&bytes).expect("JSON"));
            }
            out
        })
}

const PROBES: [&str; 3] = ["/api/tags", "/health", "/v1/effective-config"];

/// The fixture's own answer: the modal projection qtype read off its tensor table.
#[test]
fn the_fixture_is_a_q4_k_file() {
    let f = fixture();
    assert_eq!(gguf_dominant_quantization(&f.mapped.model), Some("Q4_K"));
}

/// CPU route: `/api/tags` details carry the file's quantization, format and family,
/// and `/health` agrees with `/v1/effective-config` that the backend is the CPU.
#[test]
fn cpu_route_tags_carry_the_file_quantization_and_health_says_cpu_sp13() {
    let f = fixture();
    let state = build_cpu_gguf_state(
        f.owned_model(),
        f.vocab.clone(),
        Some(f.mapped.clone()),
        &f.config,
        None,
    )
    .expect("cpu state");
    let [tags, health, ec]: [Value; 3] = get_all(state, &f.config, &PROBES)
        .try_into()
        .expect("three bodies");

    let details = &tags["models"][0]["details"];
    assert_eq!(details["quantization_level"], "Q4_K", "{tags}");
    assert_eq!(details["format"], "gguf", "{tags}");
    assert_eq!(details["family"], "llama", "{tags}");
    assert_eq!(health["compute_mode"], "cpu", "{health}");
    assert_eq!(ec["compute_class"], health["compute_mode"], "{ec} vs {health}");
}

/// SP-13: the mix llama.cpp and Ollama call `Q4_K_M` -- Q4_K projections with Q6_K in
/// `attn_v` / `ffn_down` -- is named so on `/api/tags`. Q6_K elsewhere is not that mix.
#[test]
fn tags_name_the_q4_k_m_mix_from_the_tensors() {
    for (q6k, qtype, mix) in [
        (&["ffn_down"][..], "Q4_K", "Q4_K_M"),
        (&["attn_v"][..], "Q4_K", "Q4_K_M"),
        (&["attn_q"][..], "Q4_K", "Q4_K"),
        (&["attn_output", "ffn_up", "ffn_down", "ffn_gate"][..], "Q6_K", "Q6_K"),
    ] {
        let f = fixture_with(q6k);
        let state = build_cpu_gguf_state(
            f.owned_model(),
            f.vocab.clone(),
            Some(f.mapped.clone()),
            &f.config,
            None,
        )
        .expect("cpu state");
        let [tags, _, ec]: [Value; 3] = get_all(state, &f.config, &PROBES)
            .try_into()
            .expect("three bodies");
        let level = &tags["models"][0]["details"]["quantization_level"];
        assert_eq!(level, mix, "{q6k:?}: {tags}");
        // `/v1/effective-config` keeps naming the modal tensor qtype (#4254).
        assert_eq!(ec["model"]["quantization"], qtype, "{q6k:?}: {ec}");
    }
}

/// Batched-GPU route (`--gpu --batch`): the same measured source reaches `/api/tags`,
/// and `/health` names the cached model's backend, agreeing with `/v1/effective-config`.
#[test]
fn batched_gpu_route_tags_carry_the_measured_source_sp13() {
    let f = fixture();
    let state = build_cached_gguf_state(
        f.owned_model(),
        f.vocab.clone(),
        f.mapped.clone(),
        &f.config,
        None,
    )
    .expect("cached state");
    let [tags, health, ec]: [Value; 3] = get_all(state, &f.config, &PROBES)
        .try_into()
        .expect("three bodies");

    let model = &tags["models"][0];
    assert_eq!(model["details"]["quantization_level"], "Q4_K", "{tags}");
    assert_eq!(model["details"]["format"], "gguf", "{tags}");
    assert_eq!(model["details"]["family"], "llama", "{tags}");
    let file_len = std::fs::metadata(f.config.model_path.as_ref().expect("path"))
        .expect("stat")
        .len();
    assert_eq!(model["size"], file_len, "size is the file's: {tags}");
    // The cached model is the GPU dispatch path (BUG-HEALTH-001).
    // `/health` collapses every accelerator to `gpu`; `/v1/effective-config` names which
    // one. They agree when the class is an accelerator, never `cpu`.
    assert_eq!(health["compute_mode"], "gpu", "{health}");
    let class = ec["compute_class"].as_str().expect("compute_class");
    assert!(matches!(class, "wgpu" | "cuda"), "must agree with /health gpu: {ec}");
    assert_eq!(ec["model"]["quantization"], "Q4_K", "{ec}");
}

/// The defect the batched route shipped: a cached state built without the measured
/// source serves `quantization_level` absent — the value FALSIFY-SP077-007 scores RED.
/// Pins that the test above discriminates.
#[test]
fn a_cached_state_without_its_source_names_no_quantization() {
    let f = fixture();
    let cached = realizar::gguf::OwnedQuantizedModelCachedSync::new(f.owned_model());
    let state = realizar::api::AppState::with_cached_model_and_vocab(cached, f.vocab.clone())
        .expect("state");
    let [tags]: [Value; 1] = get_all(state, &f.config, &["/api/tags"])
        .try_into()
        .expect("one body");
    assert!(
        tags["models"][0]["details"]["quantization_level"].is_null(),
        "{tags}"
    );
}
