//! User-level honesty tests for the `aprender-train-distill` binary:
//! - `run` refuses instead of training fixture stand-ins
//! - `export` refuses formats/quantizations it cannot produce (and APR inputs)
//! - `export` decodes unpadded SafeTensors headers without panicking (rc=101)
//!   and preserves real tensor shapes in `json` output.

use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_aprender-train-distill");

fn run_bin(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("spawn aprender-train-distill")
}

fn assert_rejected(args: &[&str]) {
    let out = run_bin(args);
    let code = out.status.code();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        matches!(code, Some(c) if c != 0 && c != 101) && !stderr.contains("panicked"),
        "`aprender-train-distill {}` must reject cleanly, got {code:?}\nstderr: {stderr}",
        args.join(" ")
    );
}

#[test]
fn export_refuses_quantize_apr_and_apr_input_and_preserves_unpadded_tensors() {
    let tmp = tempfile::tempdir().expect("create fixture dir");
    let dir = tmp.path();

    // Unpadded odd-length SafeTensors header (57 bytes => payload at byte 65, unaligned for f32).
    let input = dir.join("in.safetensors");
    let header = br#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    assert_eq!(header.len() % 2, 1, "unpadded header must be odd-length");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for v in [1.5_f32, -2.0, 3.25, 4.0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&input, bytes).expect("write input");
    let input_arg = input.display().to_string();

    for (format, quantize) in [
        ("safetensors", "q4_0"),
        ("json", "q8_0"),
        ("apr", "none"),
        ("onnx", "none"),
    ] {
        let out = dir.join(format!("new-{format}")).join("out");
        let out_arg = out.display().to_string();
        assert_rejected(&[
            "export",
            "-i",
            &input_arg,
            "-f",
            format,
            "-o",
            &out_arg,
            "--quantize",
            quantize,
        ]);
        let made = out.parent().is_some_and(std::path::Path::exists);
        assert!(!made, "{format} --quantize {quantize} wrote something");
    }

    // APR input must be refused rather than silently exporting zero tensors.
    let fake_apr = dir.join("model.apr");
    std::fs::write(&fake_apr, b"APR\0dummy").expect("write apr");
    let apr_out = dir.join("from-apr").join("out.safetensors");
    assert_rejected(&[
        "export",
        "-i",
        &fake_apr.display().to_string(),
        "-f",
        "safetensors",
        "-o",
        &apr_out.display().to_string(),
    ]);
    assert!(
        !apr_out.parent().is_some_and(std::path::Path::exists),
        "export created output for APR input"
    );

    // JSON export of the unpadded SafeTensors file succeeds cleanly (no panic) with real 2D shape.
    let json_out = dir.join("out.json");
    let res = run_bin(&[
        "export",
        "-i",
        &input_arg,
        "-f",
        "json",
        "-o",
        &json_out.display().to_string(),
    ]);
    assert!(
        res.status.success(),
        "unpadded export failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let text = std::fs::read_to_string(&json_out).expect("read json");
    let value: serde_json::Value = serde_json::from_str(&text).expect("parse json");
    assert_eq!(value["format"], "tensor-json");
    assert_eq!(
        value["tensors"][0]["shape"],
        serde_json::Value::from(vec![2, 2])
    );
    assert_eq!(
        value["tensors"][0]["data"],
        serde_json::Value::from(vec![1.5, -2.0, 3.25, 4.0])
    );
}

#[test]
fn run_subcommand_refuses_valid_config_and_writes_nothing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    let model = dir.join("m.safetensors");
    let header = br#"{"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0; 8]);
    std::fs::write(&model, bytes).expect("write model");

    let out_dir = dir.join("distill-out");
    let cfg = dir.join("distill.yaml");
    std::fs::write(
        &cfg,
        format!(
            "teacher:\n  model_id: \"{}\"\n\
             student:\n  model_id: \"{}\"\n\
             distillation:\n  temperature: 4.0\n  alpha: 0.7\n\
             training:\n  epochs: 2\n  batch_size: 8\n  learning_rate: 1e-4\n\
             output:\n  dir: \"{}\"\n",
            model.display(),
            model.display(),
            out_dir.display()
        ),
    )
    .expect("write yaml");
    let cfg_arg = cfg.display().to_string();

    // Config itself is valid and --dry-run succeeds.
    assert!(
        run_bin(&["validate", "-c", &cfg_arg]).status.success(),
        "fixture config must pass `validate`"
    );
    assert!(
        run_bin(&["run", "-c", &cfg_arg, "--dry-run"])
            .status
            .success(),
        "fixture config must pass `run --dry-run`"
    );

    // Executing `run` must refuse rather than training fixture stand-ins.
    let res = run_bin(&["run", "-c", &cfg_arg]);
    let code = res.status.code();
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        matches!(code, Some(c) if c != 0 && c != 101) && !stderr.contains("panicked"),
        "expected clean refusal, got {code:?}\nstderr: {stderr}"
    );
    assert!(
        stderr.contains("--backend cuda") || stderr.contains("not implemented"),
        "refusal message must explain why and what to do instead: {stderr}"
    );
    assert!(!out_dir.exists(), "run wrote output despite refusal");
}
