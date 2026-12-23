//! Regression tests for tied-embedding cache config lookup and widened SafeTensors stats.

use aprender::format::model_family::ModelFamily;
use aprender::format::model_family_loader::load_family_registry;
use aprender::format::rosetta::RosettaStone;
use aprender::serialization::safetensors::{save_safetensors, TensorMetadata};
use std::collections::BTreeMap;
use std::path::Path;

/// Write a minimal `qwen2` SafeTensors file for `size` omitting `lm_head.weight`.
fn write_tied_qwen2_safetensors(path: &Path, family: &dyn ModelFamily, size: &str) {
    let config = family.config();
    let template = &config.tensor_template;
    let sc = family.size_config(size).expect("qwen2 size variant");

    let mut names = Vec::new();
    if !template.embedding.is_empty() {
        names.push(template.embedding.clone());
    }
    if let Some(ref final_norm) = template.final_norm {
        names.push(final_norm.clone());
    }
    for layer_idx in 0..sc.num_layers {
        for pat in template.per_layer.values().flatten() {
            names.push(pat.replace("{n}", &layer_idx.to_string()));
        }
    }

    let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
    for name in names {
        if name == "lm_head.weight" {
            continue;
        }
        let entry = if name == template.embedding {
            (vec![0.1_f32; sc.hidden_dim], vec![1, sc.hidden_dim])
        } else {
            (vec![0.1_f32], vec![1])
        };
        tensors.insert(name, entry);
    }
    save_safetensors(path, &tensors).expect("write qwen2 safetensors");
}

#[test]
fn oracle_compliance_reads_cache_layout_sibling_config() {
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
    let registry = load_family_registry(&contracts).expect("load family registry");
    let family = registry.detect_from_model_type("qwen2").expect("qwen2");
    let size = "0.5b";

    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("d71534cb.safetensors");
    write_tied_qwen2_safetensors(&model, family, size);
    std::fs::write(
        dir.path().join("d71534cb.config.json"),
        r#"{"tie_word_embeddings":true}"#,
    )
    .expect("write cache config");

    let report = RosettaStone::new().inspect(&model).expect("inspect model");
    let stored: Vec<&str> = report.tensors.iter().map(|t| t.name.as_str()).collect();
    assert!(!stored.contains(&"lm_head.weight"));

    let tied = super::oracle::config_ties_embeddings(&model);
    assert!(tied, "cache-layout <hash>.config.json must be read");
    let compliance = super::oracle::build_compliance(family, &stored, Some(size), tied);
    assert!(
        compliance.is_compliant,
        "tied cache-layout model must be compliant: {compliance:?}"
    );
    assert!(
        compliance.missing_tensors.is_empty(),
        "no lm_head.weight missing when tied: {:?}",
        compliance.missing_tensors
    );

    let model_str = model.display().to_string();
    super::oracle::run(
        Some(&model_str),
        None,
        None,
        true,
        false,
        true,
        false,
        true,
        super::oracle::OracleFlags::default(),
    )
    .expect("oracle run");
}

#[test]
fn oracle_config_ties_embeddings_first_existing_candidate_wins() {
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
    let registry = load_family_registry(&contracts).expect("load family registry");
    let family = registry.detect_from_model_type("qwen2").expect("qwen2");
    let size = "0.5b";

    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("d71534cb.safetensors");
    write_tied_qwen2_safetensors(&model, family, size);
    let report = RosettaStone::new().inspect(&model).expect("inspect model");
    let stored: Vec<&str> = report.tensors.iter().map(|t| t.name.as_str()).collect();

    std::fs::write(
        dir.path().join("config.json"),
        r#"{"tie_word_embeddings":true}"#,
    )
    .expect("write config.json");

    for stem_body in [r#"{"tie_word_embeddings":false}"#, "{}", "not-json"] {
        std::fs::write(dir.path().join("d71534cb.config.json"), stem_body)
            .expect("write stem config");
        let tied = super::oracle::config_ties_embeddings(&model);
        assert!(
            !tied,
            "<stem>.config.json ({stem_body}) must not be overruled by config.json"
        );
        let compliance = super::oracle::build_compliance(family, &stored, Some(size), tied);
        assert!(!compliance.is_compliant, "untied without lm_head must fail");
        assert_eq!(
            compliance.missing_tensors,
            vec!["lm_head.weight".to_string()],
            "stem_body={stem_body}"
        );
    }

    std::fs::remove_file(dir.path().join("d71534cb.config.json")).expect("remove stem config");
    let tied = super::oracle::config_ties_embeddings(&model);
    assert!(tied, "falls back to config.json when stem config is absent");
    let compliance = super::oracle::build_compliance(family, &stored, Some(size), tied);
    assert!(compliance.is_compliant);
    assert!(compliance.missing_tensors.is_empty());
}

/// Write a SafeTensors file by hand: 8-byte LE header length, JSON header, raw tensor data.
fn write_raw_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut header: BTreeMap<String, TensorMetadata> = BTreeMap::new();
    let mut data = Vec::new();
    for &(name, dtype, shape, bytes) in entries {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.to_string(),
            TensorMetadata {
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                data_offsets: [start, end],
            },
        );
    }
    let header_json = serde_json::to_string(&header).expect("serialize safetensors header");
    let header_bytes = header_json.as_bytes();
    let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(header_bytes);
    file.extend_from_slice(&data);
    std::fs::write(path, file).expect("write safetensors");
}

#[test]
fn rosetta_fingerprint_and_validate_stats_handle_widened_safetensors_dtypes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("mixed.safetensors");
    let fp_out = dir.path().join("fingerprints.json");

    let f32_bytes: Vec<u8> = [0.25_f32, -0.5, 0.75, 1.0, -0.25, 0.5, -0.75, 1.25]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let pos_bytes: Vec<u8> = (0_i64..8).flat_map(i64::to_le_bytes).collect();
    let zero_i64_bytes: Vec<u8> = [0_i64; 8].into_iter().flat_map(i64::to_le_bytes).collect();
    let f64_bytes: Vec<u8> = [1.0_f64, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();

    write_raw_safetensors(
        &model,
        &[
            ("model.weight", "F32", &[2, 4], &f32_bytes),
            ("position_ids", "I64", &[1, 8], &pos_bytes),
            ("token_type_ids", "I64", &[1, 8], &zero_i64_bytes),
            ("scale.weight", "F64", &[4], &f64_bytes),
        ],
    );

    super::rosetta::run_fingerprint(&model, None, Some(fp_out.as_path()), None, false, true)
        .expect("fingerprint single model");
    super::rosetta::run_fingerprint(&model, Some(model.as_path()), None, None, false, true)
        .expect("fingerprint self comparison");
    super::rosetta::run_validate_stats(&model, Some(model.as_path()), None, 3.0, true, true)
        .expect("validate-stats against self (strict)");
    super::rosetta::run_validate_stats(&model, None, Some(fp_out.as_path()), 3.0, true, true)
        .expect("validate-stats against saved fingerprints (strict)");

    let raw = std::fs::read_to_string(&fp_out).expect("read fingerprints json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse fingerprints json");
    let fps = parsed["fingerprints"]
        .as_array()
        .expect("fingerprints array");
    assert_eq!(fps.len(), 4);

    let pos = fps
        .iter()
        .find(|e| e["name"].as_str() == Some("position_ids"))
        .expect("position_ids entry");
    let pos_mean = pos["mean"].as_f64().expect("position_ids mean");
    assert!(
        (pos_mean - 3.5).abs() < 1e-6,
        "expected position_ids mean 3.5, got {pos_mean}"
    );

    let tok = fps
        .iter()
        .find(|e| e["name"].as_str() == Some("token_type_ids"))
        .expect("token_type_ids entry");
    assert_eq!(tok["mean"].as_f64(), Some(0.0));
    assert_eq!(tok["zero_fraction"].as_f64(), Some(1.0));

    let scale = fps
        .iter()
        .find(|e| e["name"].as_str() == Some("scale.weight"))
        .expect("scale.weight entry");
    let scale_mean = scale["mean"].as_f64().expect("scale.weight mean");
    assert!(
        (scale_mean - 2.5).abs() < 1e-6,
        "expected scale.weight mean 2.5, got {scale_mean}"
    );
}

#[test]
fn rosetta_fingerprint_still_rejects_unreadable_safetensors_dtype() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("bad_dtype.safetensors");
    let f32_bytes: Vec<u8> = [1.0_f32, 2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_raw_safetensors(
        &model,
        &[
            ("good.weight", "F32", &[2], &f32_bytes),
            ("mystery.weight", "BOGUS_DTYPE", &[2], &[0_u8; 8]),
        ],
    );
    let err = super::rosetta::run_fingerprint(&model, None, None, None, false, true)
        .expect_err("unreadable dtype must remain an error");
    assert!(
        err.to_string().contains("mystery.weight"),
        "error should name the unreadable tensor: {err}"
    );
}
