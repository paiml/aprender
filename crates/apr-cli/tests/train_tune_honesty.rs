//! Regression tests for #6532: `apr train`, `apr tune`, `apr eval --task contamination`,
//! and `apr grad-norm` must never substitute data, weights, or results.
//!
//! All tests run the built `apr` binary on tiny scratch files created in tempdirs,
//! so they compile cleanly against both old and repaired sources.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

fn apr_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_apr"));
    cmd.env("NO_COLOR", "1");
    cmd
}

fn combined_output(out: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn dir_entries(dir: &Path) -> Vec<PathBuf> {
    if !dir.exists() {
        return Vec::new();
    }
    fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("dir entry").path())
        .collect()
}

#[cfg(feature = "training")]
const TINY_HF_CONFIG: &str = r#"{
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

#[cfg(feature = "training")]
fn write_scratch_model_dir(root: &Path) -> PathBuf {
    let model_dir = root.join("model_dir");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    fs::write(model_dir.join("config.json"), TINY_HF_CONFIG).expect("write config.json");
    model_dir
}

#[cfg(feature = "training")]
fn write_valid_pretokenized_json(path: &Path) {
    fs::write(
        path,
        r#"{"examples": [{"input_ids": [1, 2, 3, 4, 5, 6]}, {"input_ids": [2, 3, 4, 5, 6, 7]}]}"#,
    )
    .expect("write valid train json");
}

#[cfg(feature = "training")]
fn write_train_yaml(
    yaml_path: &Path,
    model_path: &Path,
    model_config: Option<&Path>,
    train_path: &Path,
    val_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    out_dir: &Path,
) {
    use std::fmt::Write as _;

    let mut yaml = format!(
        "model:\n  path: {}\n  mode: transformer\n",
        model_path.display()
    );
    if let Some(cfg) = model_config {
        let _ = writeln!(yaml, "  config: {}", cfg.display());
    }
    let _ = write!(
        yaml,
        "data:\n  train: {}\n  batch_size: 1\n  seq_len: 16\n",
        train_path.display()
    );
    if let Some(val) = val_path {
        let _ = writeln!(yaml, "  val: {}", val.display());
    }
    if let Some(tok) = tokenizer_path {
        let _ = writeln!(yaml, "  tokenizer: {}", tok.display());
    }
    let _ = write!(
        yaml,
        "optimizer:\n  name: adamw\n  lr: 0.001\ntraining:\n  epochs: 1\n  output_dir: {}\n",
        out_dir.display()
    );
    fs::write(yaml_path, yaml).expect("write train yaml");
}

// =========================================================================
// Find 1: TRAIN-apply-demo-data
// =========================================================================

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_refuses_unparsable_training_data_and_writes_nothing() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let bad_train = tmp.path().join("bad_train.jsonl");
    fs::write(&bad_train, "{\"foo\": \"bar\"}\n").expect("write bad jsonl");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).expect("create out");
    let yaml_path = tmp.path().join("ta.yaml");
    write_train_yaml(
        &yaml_path, &model_dir, None, &bad_train, None, None, &out_dir,
    );

    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_path)
        .output()
        .expect("run apr train apply");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "must refuse unparsable/columnless training data instead of demo batches:\n{text}"
    );
    assert!(
        text.contains("bad_train.jsonl"),
        "error must name the offending file:\n{text}"
    );
    assert!(
        dir_entries(&out_dir).is_empty(),
        "output_dir must remain empty on data load failure; found {:?}",
        dir_entries(&out_dir)
    );
}

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_refuses_corrupt_weights_and_writes_nothing() {
    let tmp = TempDir::new().expect("tempdir");
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, TINY_HF_CONFIG).expect("write config");
    let bad_weights = tmp.path().join("bad_weights.safetensors");
    fs::write(&bad_weights, b"not valid safetensors").expect("write bad weights");
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).expect("create out");
    let yaml_path = tmp.path().join("ta.yaml");
    write_train_yaml(
        &yaml_path,
        &bad_weights,
        Some(&cfg_path),
        &train_json,
        None,
        None,
        &out_dir,
    );

    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_path)
        .output()
        .expect("run apr train apply");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "must refuse corrupt weight file instead of random init:\n{text}"
    );
    assert!(
        text.contains("bad_weights.safetensors"),
        "error must name the corrupt weight file:\n{text}"
    );
    assert!(
        dir_entries(&out_dir).is_empty(),
        "output_dir must remain empty on weight load failure; found {:?}",
        dir_entries(&out_dir)
    );
}

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_refuses_corrupt_checkpoint_without_overwriting() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).expect("create out");
    let ckpt_path = out_dir.join("model.apr");
    let sentinel = b"CORRUPT-CHECKPOINT-BYTES-MUST-STAY-INTACT";
    fs::write(&ckpt_path, sentinel).expect("write corrupt ckpt");

    let yaml_path = tmp.path().join("ta.yaml");
    write_train_yaml(
        &yaml_path,
        &model_dir,
        None,
        &train_json,
        None,
        None,
        &out_dir,
    );

    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_path)
        .output()
        .expect("run apr train apply");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "must refuse corrupt existing checkpoint instead of restarting and overwriting:\n{text}"
    );
    assert!(
        text.contains("model.apr"),
        "error must name the corrupt checkpoint:\n{text}"
    );
    let after = fs::read(&ckpt_path).expect("read ckpt after failure");
    assert_eq!(
        after.as_slice(),
        sentinel,
        "corrupt checkpoint bytes must remain unchanged byte for byte"
    );
}

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_refuses_bad_val_data_before_training() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);
    let bad_val = tmp.path().join("bad_val.jsonl");
    fs::write(&bad_val, "{\"wrong_key\": 123}\n").expect("write bad val");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).expect("create out");
    let yaml_path = tmp.path().join("ta.yaml");
    write_train_yaml(
        &yaml_path,
        &model_dir,
        None,
        &train_json,
        Some(&bad_val),
        None,
        &out_dir,
    );

    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_path)
        .output()
        .expect("run apr train apply");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "must refuse bad validation data before training starts:\n{text}"
    );
    assert!(
        text.contains("bad_val.jsonl"),
        "error must name the bad validation file:\n{text}"
    );
    assert!(
        dir_entries(&out_dir).is_empty(),
        "nothing may be written when validation loading fails"
    );
}

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_refuses_missing_tokenizer_and_bad_model_config() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);

    // (a) Missing explicit tokenizer
    let out_tok = tmp.path().join("out_tok");
    fs::create_dir_all(&out_tok).expect("create out_tok");
    let missing_tok = tmp.path().join("missing_tokenizer.json");
    let yaml_tok = tmp.path().join("tok.yaml");
    write_train_yaml(
        &yaml_tok,
        &model_dir,
        None,
        &train_json,
        None,
        Some(&missing_tok),
        &out_tok,
    );
    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_tok)
        .output()
        .expect("run apr train apply missing tokenizer");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "missing explicit tokenizer must fail:\n{text}"
    );
    assert!(
        text.contains("missing_tokenizer.json"),
        "error must name missing tokenizer file:\n{text}"
    );
    assert!(dir_entries(&out_tok).is_empty());

    // (b) Missing explicit model.config
    let out_cfg = tmp.path().join("out_cfg");
    fs::create_dir_all(&out_cfg).expect("create out_cfg");
    let missing_cfg = tmp.path().join("missing_model_cfg.json");
    let yaml_cfg = tmp.path().join("cfg.yaml");
    write_train_yaml(
        &yaml_cfg,
        &model_dir,
        Some(&missing_cfg),
        &train_json,
        None,
        None,
        &out_cfg,
    );
    let out = apr_cmd()
        .args(["train", "apply", "--config"])
        .arg(&yaml_cfg)
        .output()
        .expect("run apr train apply missing model config");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "missing explicit model.config must fail:\n{text}"
    );
    assert!(
        text.contains("missing_model_cfg.json"),
        "error must name missing model config file:\n{text}"
    );
    assert!(dir_entries(&out_cfg).is_empty());
}

#[cfg(feature = "training")]
#[test]
fn find1_train_apply_good_scratch_run_with_val_and_profile_succeeds() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);
    let val_json = tmp.path().join("val.json");
    write_valid_pretokenized_json(&val_json);
    let out_dir = tmp.path().join("out_good");
    fs::create_dir_all(&out_dir).expect("create out_good");
    let yaml_path = tmp.path().join("good.yaml");
    write_train_yaml(
        &yaml_path,
        &model_dir,
        None,
        &train_json,
        Some(&val_json),
        None,
        &out_dir,
    );

    let out = apr_cmd()
        .args([
            "train",
            "apply",
            "--config",
            yaml_path.to_str().expect("utf8 path"),
            "--profile",
            "--profile-interval",
            "1",
        ])
        .output()
        .expect("run good apr train apply");
    let text = combined_output(&out);
    assert!(
        out.status.success(),
        "good scratch run must succeed:\n{text}"
    );
    assert!(
        text.to_lowercase().contains("random initialization"),
        "scratch pre-training must say aloud that it starts from random initialization:\n{text}"
    );
    assert!(
        !dir_entries(&out_dir).is_empty(),
        "good run must write outputs to output_dir"
    );
}

// =========================================================================
// Find 2: TRAIN-apply-flags-ignored
// =========================================================================

#[cfg(feature = "training")]
#[test]
fn find2_train_apply_refuses_every_unwired_flag_by_name() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_scratch_model_dir(tmp.path());
    let train_json = tmp.path().join("train.json");
    write_valid_pretokenized_json(&train_json);
    let out_dir = tmp.path().join("out_flags");
    fs::create_dir_all(&out_dir).expect("create out_flags");
    let yaml_path = tmp.path().join("ta.yaml");
    write_train_yaml(
        &yaml_path,
        &model_dir,
        None,
        &train_json,
        None,
        None,
        &out_dir,
    );
    let yaml_str = yaml_path.to_str().expect("utf8 yaml path");

    let cases: &[(&str, &[&str])] = &[
        ("--plan", &["--plan", "p.yaml"]),
        ("--data", &["--data", "d.jsonl"]),
        ("--model-size", &["--model-size", "0.5B"]),
        ("--model-path", &["--model-path", "m.apr"]),
        ("--num-classes", &["--num-classes", "5"]),
        ("--strategy", &["--strategy", "tpe"]),
        ("--budget", &["--budget", "20"]),
        ("--scout", &["--scout"]),
        ("--max-epochs", &["--max-epochs", "3"]),
        ("--learning-rate", &["--learning-rate", "0.001"]),
        ("--lora-rank", &["--lora-rank", "8"]),
        ("--batch-size", &["--batch-size", "4"]),
        ("--world-size", &["--world-size", "2"]),
        ("--rank", &["--rank", "0"]),
        (
            "--coordinator-addr",
            &["--coordinator-addr", "127.0.0.1:9000"],
        ),
    ];

    for (flag, extra) in cases {
        let mut cmd = apr_cmd();
        cmd.args(["train", "apply", "--config", yaml_str]);
        cmd.args(*extra);
        let out = cmd.output().expect("run apr train apply with unwired flag");
        let text = combined_output(&out);
        assert!(
            !out.status.success(),
            "flag {flag} must be refused, not silently ignored:\n{text}"
        );
        assert!(
            text.contains(flag),
            "refusal for {flag} must name the option:\n{text}"
        );
        assert!(
            dir_entries(&out_dir).is_empty(),
            "nothing may be written when {flag} is refused"
        );
    }
}

// =========================================================================
// Find 3: TUNE-hpo-runs-no-trials
// =========================================================================

#[cfg(feature = "training")]
#[test]
fn find3_tune_classify_refuses_without_plan() {
    let out = apr_cmd()
        .args(["tune", "--task", "classify", "--budget", "3"])
        .output()
        .expect("run apr tune --task classify");
    let text = combined_output(&out);
    assert!(
        !out.status.success(),
        "apr tune --task classify without --plan must refuse:\n{text}"
    );
    assert!(
        text.contains("--plan") && text.contains("apr finetune"),
        "refusal must point to --plan and apr finetune:\n{text}"
    );
}

#[cfg(feature = "training")]
#[test]
fn find3_tune_classify_with_plan_reports_zero_trials_run() {
    let text_out = apr_cmd()
        .args(["tune", "--task", "classify", "--plan", "--budget", "3"])
        .output()
        .expect("run apr tune --task classify --plan");
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(
        text_out.status.success(),
        "apr tune --task classify --plan should succeed:\n{}",
        combined_output(&text_out)
    );
    assert!(
        stdout.to_lowercase().contains("no trial") || stdout.contains("0 (plan only"),
        "text output must say plainly that no trial was run:\n{stdout}"
    );

    let json_out = apr_cmd()
        .args([
            "--json", "tune", "--task", "classify", "--plan", "--budget", "3",
        ])
        .output()
        .expect("run apr --json tune --task classify --plan");
    assert!(
        json_out.status.success(),
        "JSON plan should succeed:\n{}",
        combined_output(&json_out)
    );
    let v: serde_json::Value =
        serde_json::from_slice(&json_out.stdout).expect("valid classify plan JSON");
    assert_eq!(
        v.get("trials_run").and_then(serde_json::Value::as_u64),
        Some(0),
        "JSON must report trials_run == 0; got {v}"
    );
}

#[cfg(feature = "training")]
#[test]
fn find3_tune_refuses_unused_classify_flags_and_unknown_task() {
    let cases: &[(&str, &[&str])] = &[
        (
            "FILE",
            &["tune", "model.apr", "--task", "classify", "--plan"],
        ),
        (
            "--from-scout",
            &[
                "tune",
                "--task",
                "classify",
                "--plan",
                "--from-scout",
                "/tmp",
            ],
        ),
        (
            "--time-limit",
            &[
                "tune",
                "--task",
                "classify",
                "--plan",
                "--time-limit",
                "10m",
            ],
        ),
        (
            "--model-size",
            &[
                "tune",
                "--task",
                "classify",
                "--plan",
                "--model-size",
                "0.5B",
            ],
        ),
        (
            "--method",
            &["tune", "--task", "classify", "--plan", "--method", "lora"],
        ),
        (
            "--rank",
            &["tune", "--task", "classify", "--plan", "--rank", "8"],
        ),
        (
            "--vram",
            &["tune", "--task", "classify", "--plan", "--vram", "16"],
        ),
        ("bogus", &["tune", "--task", "bogus", "--model", "7B"]),
    ];

    for (expected, args) in cases {
        let out = apr_cmd().args(*args).output().expect("run apr tune");
        let text = combined_output(&out);
        assert!(
            !out.status.success(),
            "args {args:?} must be refused:\n{text}"
        );
        assert!(
            text.contains(expected),
            "refusal for {args:?} must mention '{expected}':\n{text}"
        );
    }
}

// =========================================================================
// Find 4: CONTAMINATION-compares-data-with-itself
// =========================================================================

#[test]
fn find4_contamination_requires_benchmark_and_measures_distinct_records() {
    let tmp = TempDir::new().expect("tempdir");
    let train_path = tmp.path().join("train.jsonl");
    let bench_path = tmp.path().join("bench.jsonl");

    fs::write(
        &train_path,
        "{\"text\": \"the quick brown fox jumps over the lazy dog again\"}\n",
    )
    .expect("write train.jsonl");
    // Record 1 contains a newline inside one JSONL record: must count as 1 sample, not 2.
    fs::write(
        &bench_path,
        "{\"prompt\": \"the quick brown fox jumps over the lazy dog again\\nsecond line\"}\n\
         {\"prompt\": \"unrelated astrophysics sentence about planetary orbits\"}\n",
    )
    .expect("write bench.jsonl");

    // Without --benchmark: must refuse instead of comparing training data to itself.
    let no_bm = apr_cmd()
        .args([
            "eval",
            "dummy.apr",
            "--task",
            "contamination",
            "--data",
            train_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run contamination without --benchmark");
    let no_bm_text = combined_output(&no_bm);
    assert!(
        !no_bm.status.success(),
        "contamination without --benchmark must refuse:\n{no_bm_text}"
    );
    assert!(
        no_bm_text.contains("--benchmark"),
        "refusal must name --benchmark:\n{no_bm_text}"
    );

    // With --benchmark: distinguishes 1 contaminated multi-line record from 1 clean record.
    let good = apr_cmd()
        .args([
            "--json",
            "eval",
            "dummy.apr",
            "--task",
            "contamination",
            "--data",
            train_path.to_str().expect("utf8"),
            "--benchmark",
            bench_path.to_str().expect("utf8"),
            "--threshold",
            "20",
        ])
        .output()
        .expect("run contamination with --benchmark");
    assert!(
        good.status.success(),
        "valid contamination run should succeed:\n{}",
        combined_output(&good)
    );
    let v: serde_json::Value =
        serde_json::from_slice(&good.stdout).expect("valid contamination JSON");
    assert_eq!(
        v["total_samples"].as_u64(),
        Some(2),
        "1 JSONL record = 1 sample: {v}"
    );
    assert_eq!(
        v["contaminated"].as_u64(),
        Some(1),
        "expected 1 contaminated: {v}"
    );
    assert_eq!(v["clean"].as_u64(), Some(1), "expected 1 clean: {v}");
}

#[test]
fn find4_contamination_refuses_bad_inputs_and_ignored_eval_flags() {
    let tmp = TempDir::new().expect("tempdir");
    let good_train = tmp.path().join("good_train.jsonl");
    let good_bench = tmp.path().join("good_bench.jsonl");
    fs::write(
        &good_train,
        "{\"text\": \"long enough training sentence for ten-gram extraction\"}\n",
    )
    .expect("write good_train");
    fs::write(
        &good_bench,
        "{\"prompt\": \"long enough benchmark question for evaluation\"}\n",
    )
    .expect("write good_bench");

    let empty_bench = tmp.path().join("empty_bench.jsonl");
    fs::write(&empty_bench, "").expect("write empty_bench");
    let short_train = tmp.path().join("short_train.jsonl");
    fs::write(&short_train, "{\"text\": \"short\"}\n").expect("write short_train");
    let bad_jsonl = tmp.path().join("malformed.jsonl");
    fs::write(
        &bad_jsonl,
        "{\"text\": \"valid line long enough\"}\nnot json\n",
    )
    .expect("write malformed");
    let no_col = tmp.path().join("no_text_col.jsonl");
    fs::write(&no_col, "{\"foo\": \"bar\"}\n").expect("write no_col");
    let fake_parquet = tmp.path().join("train.parquet");
    fs::write(&fake_parquet, b"PAR1not-supported").expect("write parquet");

    let gt = good_train.to_str().expect("utf8");
    let gb = good_bench.to_str().expect("utf8");

    let refusal_cases: &[(&str, Vec<&str>)] = &[
        (
            "empty_bench.jsonl",
            vec![
                "eval",
                "m.apr",
                "--task",
                "contamination",
                "--data",
                gt,
                "--benchmark",
                empty_bench.to_str().expect("utf8"),
            ],
        ),
        (
            "short_train.jsonl",
            vec![
                "eval",
                "m.apr",
                "--task",
                "contamination",
                "--data",
                short_train.to_str().expect("utf8"),
                "--benchmark",
                gb,
            ],
        ),
        (
            "malformed.jsonl",
            vec![
                "eval",
                "m.apr",
                "--task",
                "contamination",
                "--data",
                bad_jsonl.to_str().expect("utf8"),
                "--benchmark",
                gb,
            ],
        ),
        (
            "no_text_col.jsonl",
            vec![
                "eval",
                "m.apr",
                "--task",
                "contamination",
                "--data",
                no_col.to_str().expect("utf8"),
                "--benchmark",
                gb,
            ],
        ),
        (
            "train.parquet",
            vec![
                "eval",
                "m.apr",
                "--task",
                "contamination",
                "--data",
                fake_parquet.to_str().expect("utf8"),
                "--benchmark",
                gb,
            ],
        ),
        (
            "--benchmark",
            vec!["eval", "m.apr", "--task", "verify", "--benchmark", gb],
        ),
        (
            "--data",
            vec!["eval", "m.apr", "--task", "verify", "--data", gt],
        ),
        ("--data", vec!["eval", "m.apr", "--data", gt]),
    ];

    for (needle, args) in refusal_cases {
        let out = apr_cmd().args(args).output().expect("run apr eval");
        let text = combined_output(&out);
        assert!(!out.status.success(), "args {args:?} must fail:\n{text}");
        assert!(
            text.contains(needle),
            "refusal for {args:?} must mention '{needle}':\n{text}"
        );
    }
}

// =========================================================================
// Find 5: GRADNORM-cap-not-checked
// =========================================================================

#[test]
fn find5_grad_norm_unclipped_with_cap_exits_nonzero_and_says_not_measured() {
    let tmp = TempDir::new().expect("tempdir");
    let unclipped = tmp.path().join("unclipped.json");
    fs::write(&unclipped, r#"[{"step": 0, "grad_norm": 1000000000.0}]"#).expect("write history");

    // Text mode with --max-grad-norm: prints "not measured" and exits non-zero.
    let txt = apr_cmd()
        .args([
            "grad-norm",
            "--history-file",
            unclipped.to_str().expect("utf8"),
            "--max-grad-norm",
            "1.0",
        ])
        .output()
        .expect("run apr grad-norm text");
    let stdout = String::from_utf8_lossy(&txt.stdout);
    assert!(
        !txt.status.success(),
        "cap gate with no clipped values must not exit 0:\n{}",
        combined_output(&txt)
    );
    assert!(
        stdout.contains("not measured") && !stdout.contains("max_exceeds_cap:        false"),
        "text output must say 'not measured' instead of false:\n{stdout}"
    );

    // JSON mode with --max-grad-norm: emits null for max_exceeds_cap and exits non-zero.
    let js = apr_cmd()
        .args([
            "--json",
            "grad-norm",
            "--history-file",
            unclipped.to_str().expect("utf8"),
            "--max-grad-norm",
            "1.0",
        ])
        .output()
        .expect("run apr grad-norm json");
    assert!(
        !js.status.success(),
        "JSON cap gate with no clipped values must exit non-zero:\n{}",
        combined_output(&js)
    );
    let v: serde_json::Value = serde_json::from_slice(&js.stdout).expect("valid grad-norm JSON");
    assert!(
        v.get("max_exceeds_cap")
            .is_some_and(serde_json::Value::is_null),
        "max_exceeds_cap must be null when not checked; got {v}"
    );

    // Partial clipped history: one step clipped below cap, another missing -> still fails with null.
    let partial = tmp.path().join("partial.json");
    fs::write(
        &partial,
        r#"[{"step": 0, "grad_norm": 2.0, "grad_norm_clipped": 0.5}, {"step": 1, "grad_norm": 2.0}]"#,
    )
    .expect("write partial history");
    let part = apr_cmd()
        .args([
            "--json",
            "grad-norm",
            "--history-file",
            partial.to_str().expect("utf8"),
            "--max-grad-norm",
            "1.0",
        ])
        .output()
        .expect("run apr grad-norm partial");
    assert!(
        !part.status.success(),
        "partial clipped history must fail cap gate"
    );
    let pv: serde_json::Value = serde_json::from_slice(&part.stdout).expect("valid JSON");
    assert!(
        pv.get("max_exceeds_cap")
            .is_some_and(serde_json::Value::is_null),
        "partial clipped history must report null; got {pv}"
    );

    // Good run: all steps clipped <= cap -> exits 0 with max_exceeds_cap == false.
    let clipped = tmp.path().join("clipped.json");
    fs::write(
        &clipped,
        r#"[{"step": 0, "grad_norm": 2.0, "grad_norm_clipped": 0.9}]"#,
    )
    .expect("write clipped history");
    let ok = apr_cmd()
        .args([
            "--json",
            "grad-norm",
            "--history-file",
            clipped.to_str().expect("utf8"),
            "--max-grad-norm",
            "1.0",
        ])
        .output()
        .expect("run apr grad-norm good");
    assert!(
        ok.status.success(),
        "fully clipped history below cap must exit 0:\n{}",
        combined_output(&ok)
    );
    let ov: serde_json::Value = serde_json::from_slice(&ok.stdout).expect("valid JSON");
    assert_eq!(ov["max_exceeds_cap"].as_bool(), Some(false));
}
