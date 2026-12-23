//! Tests for train_from_yaml functionality

use crate::config::schema::check_mode_trains;
use crate::config::train::{load_config, train_from_yaml};
use std::io::Write;
use tempfile::{NamedTempFile, TempDir};

/// Write a well-formed table-mode training set and return its path.
fn write_tabular_dataset(dir: &TempDir, rows: usize, width: usize) -> std::path::PathBuf {
    let examples: Vec<String> = (0..rows)
        .map(|i| {
            let input: Vec<String> =
                (0..width).map(|j| format!("{:.4}", (i + j) as f32 * 0.01)).collect();
            let target: Vec<String> =
                (0..width).map(|j| format!("{:.4}", (i + j) as f32 * 0.02)).collect();
            format!("{{\"input\":[{}],\"target\":[{}]}}", input.join(","), target.join(","))
        })
        .collect();
    let path = dir.path().join("train.json");
    std::fs::write(&path, format!("{{\"examples\":[{}]}}", examples.join(",")))
        .expect("dataset write should succeed");
    path
}

#[test]
fn test_train_from_yaml_nonexistent() {
    let result = train_from_yaml("/nonexistent/config.yaml");
    assert!(result.is_err());
}

#[test]
fn test_train_from_yaml_malformed() {
    let yaml = "not: [valid yaml";
    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_err());
}

#[test]
fn test_train_from_yaml_invalid_config() {
    let yaml = r"
model:
  path: nonexistent_test_model.gguf

data:
  train: train.parquet
  batch_size: 0

optimizer:
  name: adam
  lr: 0.001
";
    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_err());
}

// =========================================================================
// ENT-115: Transformer Mode Tests
// =========================================================================

/// Write a small pre-tokenized LM dataset for transformer YAML tests.
fn write_lm_pretokenized_dataset(dir: &TempDir) -> std::path::PathBuf {
    let path = dir.path().join("train.json");
    std::fs::write(
        &path,
        r#"{"examples": [
            {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
            {"input_ids": [10, 11, 12, 13, 14, 15, 16, 17]},
            {"input_ids": [20, 21, 22, 23, 24, 25, 26, 27]},
            {"input_ids": [30, 31, 32, 33, 34, 35, 36, 37]}
        ]}"#,
    )
    .expect("lm dataset write should succeed");
    path
}

/// Test that transformer mode is correctly detected and uses TransformerTrainer
/// Uses a minimal config file in an empty model directory (pre-training from scratch)
#[test]
fn test_train_from_yaml_transformer_mode() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config for fast testing
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "vocab_size": 100,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "attention_bias": false
        }"#,
    )
    .expect("operation should succeed");
    let data_path = write_lm_pretokenized_dataset(&data_dir);

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 8

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());

    // Check that model file was saved
    let output_path = output_dir.path().join("final_model.json");
    assert!(output_path.exists());

    // Verify output contains transformer-specific metadata
    let output_content = std::fs::read_to_string(&output_path).expect("file read should succeed");
    assert!(output_content.contains("transformer"));
}

/// Test gradient accumulation works in transformer mode
#[test]
fn test_train_from_yaml_transformer_with_gradient_accumulation() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "vocab_size": 100,
            "max_position_embeddings": 64
        }"#,
    )
    .expect("operation should succeed");
    let data_path = write_lm_pretokenized_dataset(&data_dir);

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 8

optimizer:
  name: adamw
  lr: 0.00001

training:
  epochs: 1
  mode: causal_lm
  gradient_accumulation: 2
  warmup_steps: 1
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

/// Test mixed precision is applied correctly
#[test]
fn test_train_from_yaml_transformer_with_mixed_precision() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "vocab_size": 100,
            "max_position_embeddings": 64
        }"#,
    )
    .expect("operation should succeed");
    let data_path = write_lm_pretokenized_dataset(&data_dir);

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 8

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  mixed_precision: bf16
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

#[test]
fn test_train_from_yaml_transformer_with_config_file() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal config.json file in an empty model dir
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "attention_bias": false
        }"#,
    )
    .expect("operation should succeed");
    let data_path = write_lm_pretokenized_dataset(&data_dir);

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 64

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

// =========================================================================
// ENT-116: Text Tokenization Tests
// =========================================================================

#[test]
fn test_train_from_yaml_transformer_with_text_json() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "vocab_size": 100,
            "max_position_embeddings": 64
        }"#,
    )
    .expect("operation should succeed");

    // Create text training data in JSON format
    let data_path = data_dir.path().join("train.json");
    std::fs::write(
        &data_path,
        r#"[
            {"text": "Hello world, this is a test."},
            {"text": "Another example for training."},
            {"text": "More data for the language model."}
        ]"#,
    )
    .expect("operation should succeed");

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 32
  input_column: text

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

#[test]
fn test_train_from_yaml_transformer_with_jsonl() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{"hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64, "num_hidden_layers": 1, "vocab_size": 100, "max_position_embeddings": 64}"#,
    )
    .expect("operation should succeed");

    // Create text training data in JSONL format
    let data_path = data_dir.path().join("train.jsonl");
    std::fs::write(
        &data_path,
        r#"{"text": "First line of training data."}
{"text": "Second line of training data."}
{"text": "Third line of training data."}"#,
    )
    .expect("operation should succeed");

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 32

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

#[test]
fn test_train_from_yaml_transformer_with_pretokenized() {
    let output_dir = TempDir::new().expect("temp file creation should succeed");
    let config_dir = TempDir::new().expect("temp file creation should succeed");
    let data_dir = TempDir::new().expect("temp file creation should succeed");

    // Create a minimal model config
    let config_path = config_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{"hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64, "num_hidden_layers": 1, "vocab_size": 100, "max_position_embeddings": 64}"#,
    )
    .expect("operation should succeed");

    // Create pre-tokenized training data
    let data_path = data_dir.path().join("train.json");
    std::fs::write(
        &data_path,
        r#"{"examples": [
            {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
            {"input_ids": [10, 20, 30, 40, 50, 60]},
            {"input_ids": [100, 200, 300, 400]}
        ]}"#,
    )
    .expect("operation should succeed");

    let yaml = format!(
        r#"
model:
  path: "{}"
  mode: transformer
  config: "{}"

data:
  train: "{}"
  batch_size: 2
  seq_len: 16

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 1
  mode: causal_lm
  output_dir: "{}"
"#,
        config_dir.path().display(),
        config_path.display(),
        data_path.display(),
        output_dir.path().display()
    );

    let mut temp_file = NamedTempFile::new().expect("temp file creation should succeed");
    temp_file.write_all(yaml.as_bytes()).expect("file write should succeed");

    let result = train_from_yaml(temp_file.path());
    assert!(result.is_ok(), "unexpected error: {:?}", result.err());
}

/// Table mode compared the inputs with the targets and saved the starting weights.
fn assert_table_mode_refused(mode_line: &str) {
    let dir = TempDir::new().expect("temp dir");
    let data = write_tabular_dataset(&dir, 16, 4);
    let out = dir.path().join("out");
    let yaml = format!(
        "model:\n  path: none.gguf\n{mode_line}data:\n  train: \"{}\"\n  batch_size: 4\n\
         optimizer:\n  name: adam\n  lr: 0.001\ntraining:\n  epochs: 1\n  output_dir: \"{}\"\n",
        data.display(),
        out.display()
    );
    let mut config = NamedTempFile::new().expect("temp file");
    config.write_all(yaml.as_bytes()).expect("write config");

    let err = train_from_yaml(config.path()).expect_err("table mode must be refused");
    let msg = err.to_string();
    for want in ["does not train", "`tabular` or missing", "mode: transformer", "Trainer"] {
        assert!(msg.contains(want), "message lacks {want:?}: {msg}");
    }
    assert!(!out.exists(), "nothing may be written");
}

#[test]
fn test_train_from_yaml_refuses_a_config_without_mode() {
    assert_table_mode_refused("");
}

#[test]
fn test_train_from_yaml_refuses_mode_tabular() {
    assert_table_mode_refused("  mode: tabular\n");
}

fn minimal_manifest_yaml(arch_lines: &str) -> String {
    let body = r#"entrenar: "1.0"
name: "test-bridge"
version: "1.0.0"

model:
  source: "./models/test.safetensors"
{ARCH}
data:
  source: "./data/train.parquet"
  loader:
    batch_size: 16
    shuffle: true

optimizer:
  name: adam
  lr: 0.0001

training:
  epochs: 5
"#;
    body.replace("{ARCH}", arch_lines)
}

#[test]
fn test_manifest_refused_without_architecture_type_and_accepted_with_transformer() {
    let mut without_arch = NamedTempFile::new().expect("temp file");
    without_arch.write_all(minimal_manifest_yaml("").as_bytes()).expect("write manifest");
    let err = train_from_yaml(without_arch.path())
        .expect_err("manifest without architecture type must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("model.architecture.type: transformer"),
        "message lacks manifest fix: {msg}"
    );

    let mut with_arch = NamedTempFile::new().expect("temp file");
    let transformer_yaml = minimal_manifest_yaml("  architecture:\n    type: transformer");
    with_arch.write_all(transformer_yaml.as_bytes()).expect("write manifest");
    let spec = load_config(with_arch.path()).expect("manifest should load");
    check_mode_trains(&spec).expect("manifest with architecture.type: transformer must pass");
}
