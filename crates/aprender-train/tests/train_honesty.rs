//! Regression tests for #6532 in `aprender-train` (`entrenar`):
//! - Find 1 (`TRAIN-apply-demo-data`): `train_from_yaml` never substitutes demo batches
//!   or random weights for unreadable/corrupt inputs, never silently drops bad JSONL lines
//!   or non-integer `input_ids`, and never overwrites a corrupt checkpoint.
//! - Find 6 (`TRAIN-test-evaluator-invented`): `TestEvaluator::evaluate` and `evaluate_batch`
//!   refuse with an error rather than returning rustfmt/invented scores.
//! - Find 7 (`TRAIN-hf-dataset-mock`, behind `--features hub`): `HfDatasetFetcher::fetch`
//!   and `load_parquet` return errors rather than `Dataset::mock`.
//!
//! Designed to compile cleanly against both old and repaired sources.

use entrenar::config::train_from_yaml;
use entrenar::finetune::TestEvaluator;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const TINY_CONFIG_JSON: &str = r#"{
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
}"#;

fn make_scratch_model_dir(root: &Path) -> PathBuf {
    let dir = root.join("scratch_model");
    fs::create_dir_all(&dir).expect("create scratch_model");
    fs::write(dir.join("config.json"), TINY_CONFIG_JSON).expect("write config.json");
    dir
}

fn dir_entries(dir: &Path) -> Vec<PathBuf> {
    if !dir.exists() {
        return Vec::new();
    }
    fs::read_dir(dir).expect("read dir").map(|e| e.expect("entry").path()).collect()
}

fn write_yaml(
    yaml_path: &Path,
    model_path: &Path,
    model_config: Option<&Path>,
    train_path: &Path,
    val_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    output_dir: &Path,
) {
    use std::fmt::Write as _;

    let mut yaml = format!("model:\n  path: {}\n  mode: transformer\n", model_path.display());
    if let Some(cfg) = model_config {
        let _ = writeln!(yaml, "  config: {}", cfg.display());
    }
    let _ =
        write!(yaml, "data:\n  train: {}\n  batch_size: 1\n  seq_len: 16\n", train_path.display());
    if let Some(val) = val_path {
        let _ = writeln!(yaml, "  val: {}", val.display());
    }
    if let Some(tok) = tokenizer_path {
        let _ = writeln!(yaml, "  tokenizer: {}", tok.display());
    }
    let _ = write!(
        yaml,
        "optimizer:\n  name: adamw\n  lr: 0.001\ntraining:\n  epochs: 1\n  output_dir: {}\n",
        output_dir.display()
    );
    fs::write(yaml_path, yaml).expect("write yaml");
}

// =========================================================================
// Find 1: TRAIN-apply-demo-data
// =========================================================================

#[test]
fn find1_refuses_partial_loss_jsonl_and_non_integer_input_ids() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = make_scratch_model_dir(tmp.path());

    // (a) Line 1 valid, line 2 malformed JSON (old code silently dropped line 2)
    let partial_bad = tmp.path().join("partial_bad.jsonl");
    fs::write(&partial_bad, "{\"input_ids\": [1, 2, 3, 4]}\nnot valid json\n")
        .expect("write partial_bad.jsonl");
    let out_a = tmp.path().join("out_a");
    fs::create_dir_all(&out_a).expect("create out_a");
    let yaml_a = tmp.path().join("a.yaml");
    write_yaml(&yaml_a, &model_dir, None, &partial_bad, None, None, &out_a);
    let err_a = train_from_yaml(&yaml_a).expect_err("malformed JSONL line 2 must error");
    assert!(
        err_a.to_string().contains("partial_bad.jsonl") && err_a.to_string().contains('2'),
        "error must name file and line 2; got: {err_a}"
    );
    assert!(dir_entries(&out_a).is_empty());

    // (b) Non-integer element inside input_ids (old code silently dropped it)
    let bad_ids = tmp.path().join("bad_ids.json");
    fs::write(&bad_ids, r#"{"examples": [{"input_ids": [1, "oops", 3, 4]}]}"#)
        .expect("write bad_ids.json");
    let out_b = tmp.path().join("out_b");
    fs::create_dir_all(&out_b).expect("create out_b");
    let yaml_b = tmp.path().join("b.yaml");
    write_yaml(&yaml_b, &model_dir, None, &bad_ids, None, None, &out_b);
    let err_b = train_from_yaml(&yaml_b).expect_err("non-integer input_ids must error");
    assert!(err_b.to_string().contains("bad_ids.json"), "error must name file; got: {err_b}");
    assert!(dir_entries(&out_b).is_empty());

    // (c) Unknown extension (old code fell back to demo batches)
    let odd_ext = tmp.path().join("train.xyz");
    fs::write(&odd_ext, "hello world").expect("write train.xyz");
    let out_c = tmp.path().join("out_c");
    fs::create_dir_all(&out_c).expect("create out_c");
    let yaml_c = tmp.path().join("c.yaml");
    write_yaml(&yaml_c, &model_dir, None, &odd_ext, None, None, &out_c);
    let err_c = train_from_yaml(&yaml_c).expect_err("unknown extension must error");
    assert!(err_c.to_string().contains("train.xyz"), "error must name file; got: {err_c}");
    assert!(dir_entries(&out_c).is_empty());
}

#[test]
fn find1_refuses_corrupt_weights_and_corrupt_checkpoint_without_touching_disk() {
    let tmp = TempDir::new().expect("tempdir");
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, TINY_CONFIG_JSON).expect("write config.json");
    let valid_train = tmp.path().join("train.json");
    fs::write(&valid_train, r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}]}"#)
        .expect("write train.json");

    // (a) Corrupt safetensors file
    let bad_st = tmp.path().join("corrupt.safetensors");
    fs::write(&bad_st, b"corrupt weights").expect("write bad safetensors");
    let out_a = tmp.path().join("out_a");
    fs::create_dir_all(&out_a).expect("create out_a");
    let yaml_a = tmp.path().join("a.yaml");
    write_yaml(&yaml_a, &bad_st, Some(&cfg_path), &valid_train, None, None, &out_a);
    let err_a = train_from_yaml(&yaml_a).expect_err("corrupt safetensors must error");
    assert!(err_a.to_string().contains("corrupt.safetensors"), "got: {err_a}");
    assert!(dir_entries(&out_a).is_empty());

    // (b) Existing corrupt checkpoint in output_dir must not be overwritten
    let model_dir = make_scratch_model_dir(tmp.path());
    let out_b = tmp.path().join("out_b");
    fs::create_dir_all(&out_b).expect("create out_b");
    let ckpt = out_b.join("model-best.apr");
    let sentinel = b"DO-NOT-OVERWRITE-CORRUPT-CHECKPOINT";
    fs::write(&ckpt, sentinel).expect("write corrupt checkpoint");
    let yaml_b = tmp.path().join("b.yaml");
    write_yaml(&yaml_b, &model_dir, None, &valid_train, None, None, &out_b);
    let err_b = train_from_yaml(&yaml_b).expect_err("corrupt existing checkpoint must error");
    assert!(err_b.to_string().contains("model-best.apr"), "got: {err_b}");
    assert_eq!(fs::read(&ckpt).expect("read ckpt").as_slice(), sentinel);
}

#[test]
fn find1_good_scratch_dir_run_still_succeeds() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = make_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    fs::write(
        &train_json,
        r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [2, 3, 4, 5, 6]}]}"#,
    )
    .expect("write train.json");
    let val_json = tmp.path().join("val.json");
    fs::write(&val_json, r#"{"examples": [{"input_ids": [3, 4, 5, 6, 7]}]}"#)
        .expect("write val.json");
    let out_dir = tmp.path().join("out_ok");
    fs::create_dir_all(&out_dir).expect("create out_ok");
    let yaml = tmp.path().join("ok.yaml");
    write_yaml(&yaml, &model_dir, None, &train_json, Some(&val_json), None, &out_dir);

    train_from_yaml(&yaml).expect("scratch dir with explicit config + valid data must succeed");
    assert!(!dir_entries(&out_dir).is_empty(), "checkpoint should be written");
}

#[test]
fn find1_dir_with_safetensors_and_non_checkpoint_apr_loads_safetensors() {
    let tmp = TempDir::new().expect("tempdir");
    let scratch_dir = make_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    fs::write(&train_json, r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}]}"#)
        .expect("write train.json");

    // Run 1 produces a real model.safetensors + config.json in model_dir.
    let model_dir = tmp.path().join("pretrained_dir");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    let yaml1 = tmp.path().join("seed.yaml");
    write_yaml(&yaml1, &scratch_dir, None, &train_json, None, None, &model_dir);
    train_from_yaml(&yaml1).expect("seed run must produce model.safetensors");
    assert!(model_dir.join("model.safetensors").exists());

    // Place a non-checkpoint .apr (not model.apr / model-best.apr / model-step-N.apr) alongside it.
    fs::write(model_dir.join("adapter.apr"), b"not-a-full-model-apr").expect("write adapter.apr");

    // Loading from model_dir must prefer SafeTensors over non-checkpoint adapter.apr.
    let out_dir = tmp.path().join("out_from_st");
    fs::create_dir_all(&out_dir).expect("create out_from_st");
    let yaml2 = tmp.path().join("run2.yaml");
    write_yaml(&yaml2, &model_dir, None, &train_json, None, None, &out_dir);
    train_from_yaml(&yaml2).expect(
        "directory with model.safetensors and non-checkpoint adapter.apr must load SafeTensors",
    );
    assert!(out_dir.join("model.safetensors").exists());
}

#[test]
fn find1_dir_with_multiple_non_checkpoint_apr_files_errors_naming_both() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = make_scratch_model_dir(tmp.path());
    fs::write(model_dir.join("first.apr"), b"apr-1").expect("write first.apr");
    fs::write(model_dir.join("second.apr"), b"apr-2").expect("write second.apr");

    let train_json = tmp.path().join("train.json");
    fs::write(&train_json, r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}]}"#)
        .expect("write train.json");
    let out_dir = tmp.path().join("out_ambig");
    fs::create_dir_all(&out_dir).expect("create out_ambig");
    let yaml = tmp.path().join("ambig.yaml");
    write_yaml(&yaml, &model_dir, None, &train_json, None, None, &out_dir);

    let err = train_from_yaml(&yaml)
        .expect_err("directory with multiple non-checkpoint .apr files must error");
    let msg = err.to_string();
    assert!(
        msg.contains("first.apr") && msg.contains("second.apr"),
        "error must name both ambiguous .apr files; got: {msg}"
    );
    assert!(dir_entries(&out_dir).is_empty());
}

#[test]
fn find1_two_run_resume_succeeds_without_lora() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = make_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    fs::write(
        &train_json,
        r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [2, 3, 4, 5, 6]}]}"#,
    )
    .expect("write train.json");
    let out_dir = tmp.path().join("out_resume");
    fs::create_dir_all(&out_dir).expect("create out_resume");
    let yaml = tmp.path().join("resume.yaml");
    write_yaml(&yaml, &model_dir, None, &train_json, None, None, &out_dir);

    // Run 1: fresh training writes output_dir/model.safetensors
    train_from_yaml(&yaml).expect("first run must succeed");
    let st_path = out_dir.join("model.safetensors");
    assert!(st_path.exists(), "first run must write model.safetensors");
    let run1_bytes = fs::read(&st_path).expect("read run1 model.safetensors");

    // Run 2: same config over same output_dir must resume from model.safetensors and succeed
    train_from_yaml(&yaml).expect("second run resuming over output_dir must succeed");
    let run2_bytes = fs::read(&st_path).expect("read run2 model.safetensors");
    assert_ne!(run1_bytes, run2_bytes, "resumed run should update model weights");
}

#[test]
fn find1_two_run_resume_succeeds_with_lora() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = make_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    fs::write(
        &train_json,
        r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [2, 3, 4, 5, 6]}]}"#,
    )
    .expect("write train.json");
    let out_dir = tmp.path().join("out_lora_resume");
    fs::create_dir_all(&out_dir).expect("create out_lora_resume");
    let yaml = tmp.path().join("lora_resume.yaml");
    let yaml_text = format!(
        "model:\n  path: {}\n  mode: transformer\n\
         data:\n  train: {}\n  batch_size: 1\n  seq_len: 16\n\
         optimizer:\n  name: adamw\n  lr: 0.001\n\
         lora:\n  rank: 4\n  alpha: 8.0\n  target_modules: [q_proj, v_proj]\n\
         training:\n  epochs: 1\n  seed: 42\n  output_dir: {}\n",
        model_dir.display(),
        train_json.display(),
        out_dir.display()
    );
    fs::write(&yaml, yaml_text).expect("write lora yaml");

    // Run 1: writes adapter_model.safetensors + adapter_config.json
    train_from_yaml(&yaml).expect("first LoRA run must succeed");
    let adapter_path = out_dir.join("adapter_model.safetensors");
    assert!(adapter_path.exists(), "first LoRA run must write adapter_model.safetensors");
    let run1_bytes = fs::read(&adapter_path).expect("read run1 adapter");

    // Run 2: same LoRA config over same output_dir must resume cleanly (not mistake adapter for full weights)
    train_from_yaml(&yaml).expect("second LoRA run resuming over output_dir must succeed");
    let run2_bytes = fs::read(&adapter_path).expect("read run2 adapter");
    assert_ne!(run1_bytes, run2_bytes, "resumed LoRA run should update adapter weights");

    // Corrupt adapter_model.safetensors must fail loudly and stay untouched byte-for-byte
    let sentinel = b"CORRUPT-LORA-ADAPTER-BYTES";
    fs::write(&adapter_path, sentinel).expect("write corrupt adapter");
    let err = train_from_yaml(&yaml).expect_err("corrupt LoRA adapter must error");
    assert!(err.to_string().contains("adapter_model.safetensors"), "got: {err}");
    assert_eq!(fs::read(&adapter_path).expect("read corrupt adapter").as_slice(), sentinel);
}

// =========================================================================
// Find 6: TRAIN-test-evaluator-invented
// =========================================================================

#[test]
fn find6_test_evaluator_refuses_instead_of_inventing_results() {
    let evaluator = TestEvaluator::default().mutation_sample(20);
    let formatted_invalid_test = "#[test]\nfn t() {\n    undefined_symbol();\n}\n";

    // Uses Debug formatting so this test compiles against both the old return
    // type (EvalResult / EvalMetrics) and the repaired Result<...> signature.
    let single_dbg = format!("{:?}", evaluator.evaluate("fn f() {}", formatted_invalid_test));
    assert!(
        single_dbg.starts_with("Err("),
        "TestEvaluator::evaluate must return Err(...) instead of inventing compile/test/mutation scores; got: {single_dbg}"
    );
    assert!(
        single_dbg.contains("not measured") || single_dbg.contains("not compiled"),
        "error must explain that tests are not compiled/run/mutation-tested; got: {single_dbg}"
    );

    let samples = vec![("fn f() {}".to_string(), formatted_invalid_test.to_string())];
    let batch_dbg = format!("{:?}", evaluator.evaluate_batch(&samples));
    assert!(
        batch_dbg.starts_with("Err("),
        "TestEvaluator::evaluate_batch must return Err(...) instead of inventing coverage/latency; got: {batch_dbg}"
    );
}

// =========================================================================
// Find 7: TRAIN-hf-dataset-mock (behind --features hub)
// =========================================================================

#[cfg(feature = "hub")]
#[test]
fn find7_hf_dataset_fetcher_refuses_instead_of_returning_mock_data() {
    use entrenar::hf_pipeline::{DatasetOptions, HfDatasetFetcher};

    let fetcher = HfDatasetFetcher::default();

    let fetch_res = fetcher.fetch("no/such-dataset-xyz", DatasetOptions::default());
    let fetch_err = fetch_res
        .expect_err("HfDatasetFetcher::fetch must fail instead of returning Dataset::mock");
    assert!(
        fetch_err.to_string().to_lowercase().contains("not implemented"),
        "fetch error must say not implemented; got: {fetch_err}"
    );

    let tmp = TempDir::new().expect("tempdir");
    let junk_parquet = tmp.path().join("junk.parquet");
    fs::write(&junk_parquet, b"not parquet bytes").expect("write junk parquet");

    let pq_res = fetcher.load_parquet(&junk_parquet);
    let pq_err = pq_res
        .expect_err("HfDatasetFetcher::load_parquet must fail instead of returning Dataset::mock");
    assert!(
        pq_err.to_string().to_lowercase().contains("not implemented"),
        "load_parquet error must say not implemented; got: {pq_err}"
    );
}
