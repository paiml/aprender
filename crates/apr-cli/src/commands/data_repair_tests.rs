use std::collections::HashMap;
use std::path::PathBuf;

use tempfile::TempDir;

use super::{run_balance, run_split, select_resample_indices};

fn write_jsonl(dir: &TempDir, name: &str, lines: &[&str]) -> PathBuf {
    let path = dir.path().join(name);
    let mut body = lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }
    std::fs::write(&path, body).expect("write jsonl");
    path
}

fn non_empty_lines(path: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .expect("read file")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(String::from)
        .collect()
}

#[test]
fn run_split_refuses_null_and_missing_labels_before_writing() {
    let dir = TempDir::new().expect("tempdir");

    // Case 1: explicit null label at 1-based row 3.
    let nulls = write_jsonl(
        &dir,
        "nulls.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c","label":null}"#,
        ],
    );
    let out1 = dir.path().join("out_nulls");
    let err = run_split(&nulls, "label", 0.5, 0.0, 0.5, 42, &out1, false)
        .expect_err("null label must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 1 row(s) without a label") && msg.contains("row(s): 3"),
        "{msg}"
    );
    assert!(!out1.exists(), "output dir must not be created on refusal");

    // Case 2: missing label key at 1-based row 3.
    let missing = write_jsonl(
        &dir,
        "missing.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c"}"#,
        ],
    );
    let out2 = dir.path().join("out_missing");
    let err = run_split(&missing, "label", 0.5, 0.0, 0.5, 42, &out2, true)
        .expect_err("missing label key must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 1 row(s) without a label") && msg.contains("row(s): 3"),
        "{msg}"
    );
    assert!(!out2.exists(), "output dir must not be created on refusal");

    // Case 3: all-null label column (Arrow DataType::Null).
    let all_null = write_jsonl(
        &dir,
        "all_null.jsonl",
        &[
            r#"{"text":"a","label":null}"#,
            r#"{"text":"b","label":null}"#,
            r#"{"text":"c","label":null}"#,
        ],
    );
    let out3 = dir.path().join("out_all_null");
    let err = run_split(&all_null, "label", 0.5, 0.0, 0.5, 42, &out3, false)
        .expect_err("all-null label column must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 3 row(s) without a label") && msg.contains("row(s): 1, 2, 3"),
        "all-null column should give the unlabeled-row refusal: {msg}"
    );
    assert!(!out3.exists(), "output dir must not be created on refusal");
}

#[test]
fn run_split_overwrites_stale_val_jsonl_when_val_is_empty() {
    let dir = TempDir::new().expect("tempdir");
    let out_dir = dir.path().join("shared_out");

    // First run: 10 single-class rows produce a non-empty val.jsonl.
    let first_lines: Vec<String> = (0..10)
        .map(|i| format!(r#"{{"text":"r{i}","label":0}}"#))
        .collect();
    let first_refs: Vec<&str> = first_lines.iter().map(String::as_str).collect();
    let first_input = write_jsonl(&dir, "ten.jsonl", &first_refs);
    run_split(&first_input, "label", 0.8, 0.1, 0.1, 42, &out_dir, false)
        .expect("first split succeeds");
    assert_eq!(
        non_empty_lines(&out_dir.join("val.jsonl")).len(),
        1,
        "first split should populate val.jsonl"
    );

    // Second run into the SAME folder: 2 rows (1 per label) -> val gets 0 rows.
    let second_input = write_jsonl(
        &dir,
        "two.jsonl",
        &[r#"{"text":"x","label":0}"#, r#"{"text":"y","label":1}"#],
    );
    run_split(&second_input, "label", 0.8, 0.1, 0.1, 42, &out_dir, false)
        .expect("second split succeeds");

    let val_lines = non_empty_lines(&out_dir.join("val.jsonl"));
    assert!(
        val_lines.is_empty(),
        "stale val.jsonl rows from earlier split must not remain: {val_lines:?}"
    );
    let total = non_empty_lines(&out_dir.join("train.jsonl")).len()
        + val_lines.len()
        + non_empty_lines(&out_dir.join("test.jsonl")).len();
    assert_eq!(total, 2, "all 2 source rows must be conserved");
}

#[test]
fn run_split_refuses_invalid_ratios_before_writing() {
    let dir = TempDir::new().expect("tempdir");
    let input = write_jsonl(
        &dir,
        "data.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c","label":1}"#,
            r#"{"text":"d","label":1}"#,
        ],
    );

    for (idx, (tr, va, te)) in [
        (1.5, -0.5, 0.0),
        (0.8, -0.1, 0.3),
        (f64::NAN, 0.5, 0.5),
        (f64::INFINITY, 0.0, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let out_dir = dir.path().join(format!("bad_ratio_{idx}"));
        assert!(
            run_split(&input, "label", tr, va, te, 42, &out_dir, false).is_err(),
            "run_split must reject ratios ({tr}, {va}, {te})"
        );
        assert!(
            !out_dir.exists(),
            "output dir must not be created for invalid ratios"
        );
    }
}

#[test]
fn run_split_same_seed_writes_byte_identical_files() {
    let dir = TempDir::new().expect("tempdir");
    // 8 distinct labels x 4 rows each -> 8! = 40,320 random HashMap orders per run on old code,
    // and every part (train/val/test) receives rows under 0.5 / 0.25 / 0.25.
    let lines: Vec<String> = (0..32)
        .map(|i| format!(r#"{{"text":"row_{i}","label":{}}}"#, i / 4))
        .collect();
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let input = write_jsonl(&dir, "multi_label.jsonl", &refs);

    let first_out = dir.path().join("run_0");
    run_split(&input, "label", 0.5, 0.25, 0.25, 42, &first_out, true).expect("first split");
    let expected_train = std::fs::read(first_out.join("train.jsonl")).expect("read train");
    let expected_test = std::fs::read(first_out.join("test.jsonl")).expect("read test");
    let expected_val = std::fs::read(first_out.join("val.jsonl")).expect("read val");
    assert!(
        !expected_train.is_empty(),
        "train.jsonl must contain rows for 0.5 share"
    );
    assert!(
        !expected_test.is_empty(),
        "test.jsonl must contain rows for 0.25 share"
    );
    assert!(
        !expected_val.is_empty(),
        "val.jsonl must contain rows for 0.25 share"
    );

    for run in 1..10 {
        let out = dir.path().join(format!("run_{run}"));
        run_split(&input, "label", 0.5, 0.25, 0.25, 42, &out, true).expect("repeat split");
        assert_eq!(
            std::fs::read(out.join("train.jsonl")).expect("read train"),
            expected_train,
            "train.jsonl bytes differed on run {run}"
        );
        assert_eq!(
            std::fs::read(out.join("test.jsonl")).expect("read test"),
            expected_test,
            "test.jsonl bytes differed on run {run}"
        );
        assert_eq!(
            std::fs::read(out.join("val.jsonl")).expect("read val"),
            expected_val,
            "val.jsonl bytes differed on run {run}"
        );
    }
}

#[test]
fn run_balance_refuses_missing_and_null_labels_before_writing() {
    let dir = TempDir::new().expect("tempdir");

    // Missing label key at 1-based row 3 (with a blank line beforehand to verify non-blank numbering).
    let missing = write_jsonl(
        &dir,
        "bal_missing.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            "",
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c"}"#,
        ],
    );
    let out1 = dir.path().join("out_missing.jsonl");
    let err = run_balance(
        &missing,
        "label",
        "oversample",
        None,
        42,
        Some(&out1),
        false,
    )
    .expect_err("missing label key must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 1 row(s) without a label") && msg.contains("row(s): 3"),
        "1-based non-blank row 3 expected: {msg}"
    );
    assert!(!out1.exists(), "output file must not be written on refusal");

    // Explicit null label at 1-based row 2.
    let explicit_null = write_jsonl(
        &dir,
        "bal_null.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":null}"#,
            r#"{"text":"c","label":1}"#,
        ],
    );
    let out2 = dir.path().join("out_null.jsonl");
    let err = run_balance(
        &explicit_null,
        "label",
        "undersample",
        None,
        42,
        Some(&out2),
        false,
    )
    .expect_err("explicit null label must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("has 1 row(s) without a label") && msg.contains("row(s): 2"),
        "1-based row 2 expected: {msg}"
    );
    assert!(!out2.exists(), "output file must not be written on refusal");
}

#[test]
fn run_balance_sqrt_inverse_refuses_null_non_integer_and_out_of_range_labels() {
    let dir = TempDir::new().expect("tempdir");

    // Unlabeled row (null).
    let with_null = write_jsonl(
        &dir,
        "sqrt_null.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":null}"#,
            r#"{"text":"c","label":1}"#,
        ],
    );
    let err = run_balance(&with_null, "label", "sqrt-inverse", Some(2), 42, None, true)
        .expect_err("sqrt-inverse must refuse null labels");
    let msg = err.to_string();
    assert!(
        msg.contains("has 1 row(s) without a label") && msg.contains("row(s): 2"),
        "{msg}"
    );

    // Non-integer labels ("cat", "dog").
    let strings = write_jsonl(
        &dir,
        "sqrt_str.jsonl",
        &[
            r#"{"text":"a","label":"cat"}"#,
            r#"{"text":"b","label":"dog"}"#,
        ],
    );
    let err = run_balance(&strings, "label", "sqrt-inverse", None, 42, None, true)
        .expect_err("sqrt-inverse must refuse non-integer labels");
    let msg = err.to_string();
    assert!(
        msg.contains("cat") && msg.contains("dog"),
        "error must name offending labels: {msg}"
    );

    // Out-of-range label (label 5 with num_classes=2, and negative label -1).
    let out_of_range = write_jsonl(
        &dir,
        "sqrt_oor.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":5}"#,
            r#"{"text":"c","label":-1}"#,
        ],
    );
    let err = run_balance(
        &out_of_range,
        "label",
        "sqrt-inverse",
        Some(2),
        42,
        None,
        true,
    )
    .expect_err("sqrt-inverse must refuse out-of-range labels");
    let msg = err.to_string();
    assert!(
        msg.contains("-1") && msg.contains('5'),
        "error must name out-of-range labels: {msg}"
    );
}

#[test]
fn select_resample_indices_is_deterministic_and_matches_pinned_order() {
    // 8 distinct classes: old code iterated HashMap in random order.
    let mut first = Vec::new();
    for run in 0..12 {
        let mut map = HashMap::new();
        for c in 0..8usize {
            map.insert(format!("c{c}"), vec![c * 2, c * 2 + 1]);
        }
        let chosen = select_resample_indices(&map, 2, 42);
        if run == 0 {
            first = chosen;
        } else {
            assert_eq!(chosen, first, "selected indices drifted on run {run}");
        }
    }

    // Pinned undersampling order for seed 0 under fixed 64-bit ARX hash:
    // H4 < H5 < H1 < H3 < H2 < H0 => top 3 indices are [4, 5, 1].
    let mut single = HashMap::new();
    single.insert("0".to_string(), vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(select_resample_indices(&single, 3, 0), vec![4, 5, 1]);
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn run_balance_concurrent_runs_produce_independent_outputs() {
    let dir = TempDir::new().expect("tempdir");
    let shared_tmp = std::env::temp_dir().join("apr-resample-tmp.jsonl");
    let sentinel = "do-not-touch-apr-resample-tmp\n";
    std::fs::write(&shared_tmp, sentinel).expect("write sentinel");
    let _cleanup = RemoveOnDrop(shared_tmp.clone());

    let mut handles = Vec::new();
    for worker in 0..4usize {
        let tag = format!("worker{worker}");
        let input_path = dir.path().join(format!("in_{worker}.jsonl"));
        let output_path = dir.path().join(format!("out_{worker}.jsonl"));
        let mut lines = Vec::new();
        for i in 0..12 {
            let label = if i < 9 { 0 } else { 1 };
            lines.push(format!(r#"{{"text":"{tag}_{i}","label":{label}}}"#));
        }
        std::fs::write(&input_path, format!("{}\n", lines.join("\n"))).expect("write input");

        handles.push(std::thread::spawn(move || {
            for iter in 0..15 {
                let strategy = if iter % 2 == 0 {
                    "oversample"
                } else {
                    "undersample"
                };
                run_balance(
                    &input_path,
                    "label",
                    strategy,
                    None,
                    42,
                    Some(&output_path),
                    true,
                )
                .expect("concurrent run_balance should succeed");

                let out_lines = non_empty_lines(&output_path);
                let expected_len = if strategy == "oversample" { 18 } else { 6 };
                assert_eq!(out_lines.len(), expected_len);
                for line in &out_lines {
                    assert!(
                        line.contains(&tag),
                        "cross-run contamination: expected {tag} in {line}"
                    );
                }
            }
        }));
    }

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }
    assert_eq!(
        std::fs::read_to_string(&shared_tmp).expect("sentinel must survive untouched"),
        sentinel,
        "run_balance must never touch shared temp file {}",
        shared_tmp.display()
    );
}

#[test]
fn run_balance_sqrt_inverse_refuses_non_canonical_integer_labels() {
    let dir = TempDir::new().expect("tempdir");

    for (name, bad_label) in [
        ("leading_zero", "00"),
        ("plus_zero", "+0"),
        ("neg_zero", "-0"),
    ] {
        let input = write_jsonl(
            &dir,
            &format!("sqrt_{name}.jsonl"),
            &[
                r#"{"text":"a","label":"0"}"#,
                r#"{"text":"b","label":"0"}"#,
                r#"{"text":"c","label":"0"}"#,
                &format!(r#"{{"text":"d","label":"{bad_label}"}}"#),
                r#"{"text":"e","label":"1"}"#,
            ],
        );
        let err = run_balance(&input, "label", "sqrt-inverse", Some(2), 42, None, true)
            .expect_err("non-canonical integer label must be refused, not overwrite class 0");
        let msg = err.to_string();
        assert!(
            msg.contains(bad_label),
            "error must name offending label '{bad_label}': {msg}"
        );
    }
}

#[test]
fn run_balance_refuses_mixed_type_and_non_scalar_labels() {
    let dir = TempDir::new().expect("tempdir");

    let cases: [(&str, &[&str]); 5] = [
        (
            "mixed_int_str",
            &[
                r#"{"text":"a","label":0}"#,
                r#"{"text":"b","label":"0"}"#,
                r#"{"text":"c","label":1}"#,
            ],
        ),
        (
            "mixed_non_scalar",
            &[
                r#"{"text":"a","label":{"k":1}}"#,
                r#"{"text":"b","label":[1,2]}"#,
                r#"{"text":"c","label":true}"#,
            ],
        ),
        (
            "uniform_bool",
            &[
                r#"{"text":"a","label":true}"#,
                r#"{"text":"b","label":false}"#,
            ],
        ),
        (
            "uniform_float",
            &[r#"{"text":"a","label":1.5}"#, r#"{"text":"b","label":2.5}"#],
        ),
        (
            "uniform_object",
            &[
                r#"{"text":"a","label":{"k":1}}"#,
                r#"{"text":"b","label":{"k":2}}"#,
            ],
        ),
    ];

    for (name, lines) in cases {
        let input = write_jsonl(&dir, &format!("{name}.jsonl"), lines);
        let out = dir.path().join(format!("out_{name}.jsonl"));
        assert!(
            run_balance(&input, "label", "oversample", None, 42, Some(&out), true).is_err(),
            "{name} labels must be refused"
        );
        assert!(!out.exists(), "{name} refusal must not write output file");
    }
}

#[test]
fn run_split_failure_halfway_must_not_clobber_existing_files() {
    let dir = TempDir::new().expect("tempdir");
    let out_dir = dir.path().join("existing_out");
    std::fs::create_dir_all(&out_dir).expect("mkdir");

    let old_train = "{\"text\":\"keep_me\",\"label\":0}\n";
    std::fs::write(out_dir.join("train.jsonl"), old_train).expect("write old train");
    // Directory at val.jsonl guarantees val write fails after train/test would be written.
    std::fs::create_dir(out_dir.join("val.jsonl")).expect("mkdir val blocker");

    let input = write_jsonl(
        &dir,
        "in.jsonl",
        &[
            r#"{"text":"new_a","label":0}"#,
            r#"{"text":"new_b","label":0}"#,
            r#"{"text":"new_c","label":1}"#,
            r#"{"text":"new_d","label":1}"#,
        ],
    );
    assert!(
        run_split(&input, "label", 0.5, 0.25, 0.25, 42, &out_dir, true).is_err(),
        "run_split must fail when val.jsonl cannot be written"
    );
    assert_eq!(
        std::fs::read_to_string(out_dir.join("train.jsonl")).expect("read train"),
        old_train,
        "failed run_split must not overwrite existing train.jsonl before failing"
    );

    // Also verify run_balance in-place (input == output) succeeds atomically and
    // refusing a directory target leaves no staging file behind.
    let in_place = write_jsonl(
        &dir,
        "in_place.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c","label":1}"#,
        ],
    );
    run_balance(
        &in_place,
        "label",
        "oversample",
        None,
        42,
        Some(&in_place),
        true,
    )
    .expect("in-place run_balance should succeed");
    assert_eq!(non_empty_lines(&in_place).len(), 4);

    let dir_target = dir.path().join("dir_target");
    std::fs::create_dir(&dir_target).expect("mkdir dir_target");
    assert!(
        run_balance(
            &in_place,
            "label",
            "oversample",
            None,
            42,
            Some(&dir_target),
            true
        )
        .is_err(),
        "directory --output must be refused"
    );
}

const DATA_CHILD_ENV: &str = "APR_DATA_REPAIR_CHILD";
const DATA_IN_ENV: &str = "APR_DATA_REPAIR_IN";
const DATA_OUT_ENV: &str = "APR_DATA_REPAIR_OUT";
const DATA_BEGIN: &str = "<<<APR-DATA-JSON-BEGIN>>>";
const DATA_END: &str = "<<<APR-DATA-JSON-END>>>";
const DATA_TEST_PATH: &str =
    "commands::data::data_repair_tests::run_split_json_report_matches_written_files_and_cli_parses_negative_val";

#[test]
fn run_split_json_report_matches_written_files_and_cli_parses_negative_val() {
    if std::env::var(DATA_CHILD_ENV).is_ok() {
        let input = PathBuf::from(std::env::var(DATA_IN_ENV).expect("DATA_IN_ENV"));
        let out = PathBuf::from(std::env::var(DATA_OUT_ENV).expect("DATA_OUT_ENV"));
        ::std::println!("{DATA_BEGIN}");
        run_split(&input, "label", 0.5, 0.0, 0.5, 42, &out, true).expect("child split");
        ::std::println!("{DATA_END}");
        return;
    }

    // CLI parser accepts `--val=-0.5` and runtime validation rejects it.
    let parsed = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use clap::Parser;
            crate::Cli::try_parse_from([
                "apr",
                "data",
                "split",
                "in.jsonl",
                "-o",
                "out",
                "--train",
                "1.5",
                "--val=-0.5",
                "--test",
                "0",
            ])
        })
        .expect("spawn parse thread")
        .join()
        .expect("join parse thread");
    assert!(
        parsed.is_ok(),
        "CLI must accept --val=-0.5 flag syntax: {parsed:?}"
    );

    let dir = TempDir::new().expect("tempdir");
    let input = write_jsonl(
        &dir,
        "report.jsonl",
        &[
            r#"{"text":"a","label":0}"#,
            r#"{"text":"b","label":0}"#,
            r#"{"text":"c","label":1}"#,
            r#"{"text":"d","label":1}"#,
        ],
    );
    let out_dir = dir.path().join("split_out");

    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .args(["--exact", DATA_TEST_PATH, "--nocapture", "--test-threads=1"])
        .env(DATA_CHILD_ENV, "1")
        .env(DATA_IN_ENV, &input)
        .env(DATA_OUT_ENV, &out_dir)
        .output()
        .expect("spawn child");
    assert!(
        output.status.success(),
        "child failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let start = stdout.find(DATA_BEGIN).expect("BEGIN") + DATA_BEGIN.len();
    let end = stdout[start..].find(DATA_END).expect("END");
    let json: serde_json::Value =
        serde_json::from_str(stdout[start..start + end].trim()).expect("single JSON value");

    for part in ["train", "val", "test"] {
        let path = PathBuf::from(json[part]["path"].as_str().expect("part path"));
        let reported = json[part]["samples"].as_u64().expect("part samples") as usize;
        assert!(
            path.exists(),
            "reported {part} file must exist: {}",
            path.display()
        );
        assert_eq!(
            non_empty_lines(&path).len(),
            reported,
            "reported {part} sample count must match written lines"
        );
    }
    assert_eq!(json["val"]["samples"].as_u64(), Some(0));
}
