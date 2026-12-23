//! `apr train plan --format yaml` text: the bytes serde_yaml_ng wrote for a plan manifest,
//! pinned so the swap to serde-saphyr (#5209) is judged on a measurement.
//!
//! The manifest is a `serde_json::Value` shaped as `pretrain_plan_manifest` builds it (keys
//! inserted in sorted order), the same input the old `serde_yaml::to_string` took.

use serde_json::json;

const SERDE_YAML_NG_GOLDEN: &str = "\
config: cfg.yaml
data:
  batch_size: 8
  seq_len: 1024
  train: data/train.parquet
model:
  mode: Pretrain
  path: model/
optimizer:
  lr: 0.0003
  name: adamw
task: pretrain
training:
  epochs: 3
  gradient_accumulation: 1
  mixed_precision: bf16
  mode: Causal
  output_dir: out
  warmup_steps: 100
verdict: ready
";

#[test]
fn plan_yaml_text_is_what_serde_yaml_ng_wrote() {
    // Keys are inserted in sorted order, so the text does not depend on whether a
    // transitive dependency switches serde_json's `preserve_order` on in this build.
    let plan = json!({
        "config": "cfg.yaml",
        "data": {"batch_size": 8, "seq_len": 1024, "train": "data/train.parquet"},
        "model": {"mode": "Pretrain", "path": "model/"},
        "optimizer": {"lr": 0.0003, "name": "adamw"},
        "task": "pretrain",
        "training": {
            "epochs": 3,
            "gradient_accumulation": 1,
            "mixed_precision": "bf16",
            "mode": "Causal",
            "output_dir": "out",
            "warmup_steps": 100,
        },
        "verdict": "ready",
    });
    let rendered = serde_saphyr::to_string(&plan).expect("plan renders as YAML");
    assert_eq!(rendered, SERDE_YAML_NG_GOLDEN);
}

#[cfg(feature = "training")]
fn write_train_config(dir: &std::path::Path, extra_model_lines: &str) -> std::path::PathBuf {
    let model = dir.join("model.safetensors");
    let data = dir.join("train.json");
    let out = dir.join("out");
    std::fs::write(&model, b"stub").expect("write model");
    std::fs::write(&data, b"{}").expect("write data");
    let cfg = dir.join("config.yaml");
    let yaml = format!(
        "model:\n  path: \"{}\"\n{extra_model_lines}data:\n  train: \"{}\"\n  batch_size: 4\n\
         optimizer:\n  name: adam\n  lr: 0.001\ntraining:\n  epochs: 1\n  output_dir: \"{}\"\n",
        model.display(),
        data.display(),
        out.display()
    );
    std::fs::write(&cfg, yaml).expect("write config");
    cfg
}

#[cfg(feature = "training")]
fn assert_refusal_output(output: &std::process::Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "expected non-zero exit, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );
    for want in [
        "does not train",
        "`tabular` or missing",
        "model.mode: transformer",
        "model.architecture.type: transformer",
        "Trainer",
    ] {
        assert!(stderr.contains(want), "stderr lacks {want:?}:\n{stderr}");
    }
}

#[cfg(feature = "training")]
fn dir_entries(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

#[cfg(feature = "training")]
#[test]
fn train_apply_refuses_table_mode_without_writing_temp_config() {
    let fixture = tempfile::tempdir().expect("fixture dir");
    let cfg = write_train_config(fixture.path(), "");
    let tmp = tempfile::tempdir().expect("fresh tmpdir");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["train", "apply", "--config"])
        .arg(cfg)
        .args(["--seed", "1"])
        .env("NO_COLOR", "1")
        .env("TMPDIR", tmp.path())
        .output()
        .expect("run apr train apply");

    assert_refusal_output(&output);
    let leftover = dir_entries(tmp.path());
    assert!(leftover.is_empty(), "TMPDIR is not empty: {leftover:?}");
}

#[cfg(feature = "training")]
#[test]
fn train_apply_removes_temp_config_when_training_fails() {
    let fixture = tempfile::tempdir().expect("fixture dir");
    let bad_model_cfg = fixture.path().join("config.json");
    std::fs::write(&bad_model_cfg, b"{}").expect("write bad model config");
    let extra = format!(
        "  mode: transformer\n  config: \"{}\"\n",
        bad_model_cfg.display()
    );
    let cfg = write_train_config(fixture.path(), &extra);
    let tmp = tempfile::tempdir().expect("fresh tmpdir");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["train", "apply", "--config"])
        .arg(cfg)
        .args(["--seed", "1"])
        .env("NO_COLOR", "1")
        .env("TMPDIR", tmp.path())
        .output()
        .expect("run apr train apply");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "expected non-zero exit for invalid model config"
    );
    assert!(
        stderr.contains("hidden_size"),
        "expected model config failure, got:\n{stderr}"
    );
    let leftover = dir_entries(tmp.path());
    assert!(leftover.is_empty(), "TMPDIR is not empty: {leftover:?}");
}

#[cfg(feature = "training")]
#[test]
fn train_plan_refuses_table_mode() {
    let fixture = tempfile::tempdir().expect("fixture dir");
    let cfg = write_train_config(fixture.path(), "");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["train", "plan", "--config"])
        .arg(cfg)
        .env("NO_COLOR", "1")
        .output()
        .expect("run apr train plan");

    assert_refusal_output(&output);
}
