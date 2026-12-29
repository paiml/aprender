use super::*;

const VALID_YAML: &str = r#"
schema: apr-pretrain/v1
run_id: phase1-test
seed: 42
tokenizer:
  artifact: artifacts/tok.vocab
  vocab_size_aligned: 32768
data:
  seq_len: 1024
  global_batch_tokens: 8192
  stages:
    - name: foundation
      tokens: 100000
      mixture:
        web: 0.7
        code: 0.3
architecture:
  family: dense_transformer
  d_model: 256
  n_layers: 4
optimizer:
  matrix_opt: adamw
  matrix_lr: 0.0003
  aux_opt: adamw
  aux_lr: 0.0003
  weight_decay: 0.1
  schedule:
    kind: wsd
    warmup_steps: 10
    decay_fraction: 0.1
jidoka:
  max_grad_norm: 1.0
  abort_on_nan_steps: 1
  max_mtp_gap: 1.0
  min_expert_load_ratio: 0.15
  checkpoint_every_tokens: 10000
"#;

#[test]
fn valid_manifest_passes() {
    let manifest = PretrainManifest::from_yaml_str(VALID_YAML).unwrap();
    assert_eq!(manifest.schema, SCHEMA_VERSION);
    assert_eq!(manifest.tokenizer.vocab_size_aligned, 32768);
}

#[test]
fn rejects_bad_schema_mixture_and_vocab() {
    assert!(PretrainManifest::from_yaml_str(&VALID_YAML.replace("apr-pretrain/v1", "v0")).is_err());
    assert!(PretrainManifest::from_yaml_str(&VALID_YAML.replace("code: 0.3", "code: 0.2")).is_err());
    assert!(PretrainManifest::from_yaml_str(&VALID_YAML.replace("32768", "32769")).is_err());
}

#[test]
fn rejects_empty_artifact_non_divisible_batch_and_bad_arch() {
    assert!(
        PretrainManifest::from_yaml_str(&VALID_YAML.replace("artifacts/tok.vocab", "   ")).is_err()
    );
    assert!(PretrainManifest::from_yaml_str(&VALID_YAML.replace("8192", "8193")).is_err());
    assert!(
        PretrainManifest::from_yaml_str(&VALID_YAML.replace("d_model: 256", "d_model: 0")).is_err()
    );
    assert!(
        PretrainManifest::from_yaml_str(&VALID_YAML.replace("n_layers: 4", "n_layers: 0")).is_err()
    );
    assert!(PretrainManifest::from_yaml_str(
        &VALID_YAML.replace("matrix_lr: 0.0003", "matrix_lr: .nan")
    )
    .is_err());
}
