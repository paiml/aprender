//! An APR source that says little about its model is completed from the
//! `config.json` beside it, and one that says much keeps what it says (#6532).

use super::super::*;
use crate::format::v2::AprV2Reader;
use tempfile::TempDir;

const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama",
    "num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,
    "vocab_size":40,"rope_theta":10000.0}"#;

/// `m.apr` made from SafeTensors with no `config.json` anywhere near it.
fn bare_apr(dir: &Path, hidden: usize) -> std::path::PathBuf {
    let src = dir.join("m.safetensors");
    let mut tensors = BTreeMap::new();
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![40, hidden]),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![hidden, hidden],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![hidden, hidden],
        ),
    ] {
        let n = shape.iter().product();
        tensors.insert(name.to_string(), (vec![0.25f32; n], shape));
    }
    save_safetensors(&src, &tensors).expect("write");
    let apr = dir.join("m.apr");
    apr_convert(&src, &apr, ConvertOptions::default()).expect("bare apr");
    apr
}

fn converted(src: &Path, out: &Path, quantize: Option<QuantizationType>) -> AprV2Metadata {
    let options = ConvertOptions {
        quantize,
        ..Default::default()
    };
    apr_convert(src, out, options).expect("convert");
    let bytes = fs::read(out).expect("read apr");
    AprV2Reader::from_bytes(&bytes)
        .expect("parse apr")
        .metadata()
        .clone()
}

#[test]
fn config_json_beside_a_bare_apr_states_what_the_apr_does_not() {
    // At 16 the APR states no head count; at 128 it states a guess of 2.
    for hidden in [16, 128] {
        let dir = TempDir::new().expect("tempdir");
        let src = bare_apr(dir.path(), hidden);
        fs::write(dir.path().join("config.json"), CONFIG).expect("config");
        for quant in [
            None,
            Some(QuantizationType::Int8),
            Some(QuantizationType::Fp16),
            Some(QuantizationType::Q4K),
        ] {
            let meta = converted(&src, &dir.path().join("n.apr"), quant);
            let case = format!("hidden {hidden}, {quant:?}");
            assert_eq!(meta.architecture.as_deref(), Some("llama"), "{case}");
            assert_eq!(meta.model_type, "llama", "{case}");
            assert_eq!(
                meta.hf_architecture.as_deref(),
                Some("LlamaForCausalLM"),
                "{case}"
            );
            assert_eq!(meta.hf_model_type.as_deref(), Some("llama"), "{case}");
            assert_eq!(meta.num_heads, Some(4), "{case}");
            assert_eq!(meta.num_kv_heads, Some(2), "{case}");
            assert_eq!(meta.rope_theta, Some(10000.0), "{case}");
        }
    }
}

#[test]
fn what_an_apr_states_wins_over_config_json() {
    let dir = TempDir::new().expect("tempdir");
    let src = bare_apr(dir.path(), 128);
    fs::write(dir.path().join("config.json"), CONFIG).expect("config");
    let stated = dir.path().join("stated.apr");
    converted(&src, &stated, None);
    let other = CONFIG
        .replace("\"num_attention_heads\":4", "\"num_attention_heads\":8")
        .replace("10000.0", "500.0");
    fs::write(dir.path().join("config.json"), other).expect("config");
    let meta = converted(&stated, &dir.path().join("n.apr"), None);
    assert_eq!(meta.num_heads, Some(4));
    assert_eq!(meta.rope_theta, Some(10000.0));
}

#[test]
fn config_json_wins_over_the_guesses_of_an_import_that_had_none() {
    let dir = TempDir::new().expect("tempdir");
    bare_apr(dir.path(), 128);
    let imported = dir.path().join("i.apr");
    let options = ImportOptions {
        allow_no_config: true,
        strict: false,
        ..Default::default()
    };
    let src = dir.path().join("m.safetensors");
    apr_import(src.to_str().expect("utf-8"), &imported, options).expect("import");
    fs::write(dir.path().join("config.json"), CONFIG).expect("config");
    let meta = converted(&imported, &dir.path().join("n.apr"), None);
    assert_eq!(meta.model_type, "llama");
    assert_eq!(meta.num_heads, Some(4));
    assert_eq!(meta.rope_theta, Some(10000.0));
}

#[test]
fn a_head_count_stated_under_its_hf_name_wins_over_config_json() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("a.apr");
    let mut metadata = AprV2Metadata::new("llama");
    metadata.custom.insert(
        "num_attention_heads".to_string(),
        serde_json::Value::from(8),
    );
    let mut writer = crate::format::v2::AprV2Writer::new(metadata);
    writer.add_f32_tensor("model.norm.weight", vec![4], &[0.5; 4]);
    fs::write(&src, writer.write().expect("serialize")).expect("write apr");
    fs::write(dir.path().join("config.json"), CONFIG).expect("config");
    let meta = converted(&src, &dir.path().join("n.apr"), None);
    assert_eq!(meta.num_heads, Some(8));
    assert!(!meta.custom.contains_key("num_attention_heads"));
}
