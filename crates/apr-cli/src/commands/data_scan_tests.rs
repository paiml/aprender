//! Every command that says a model is sound has to read its tensor data first (#6532).

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor};
use aprender::format::rosetta::RosettaStone;
use aprender::format::v2::{AprV2Metadata, AprV2Writer};
use aprender::serialization::safetensors::{save_safetensors, MappedSafeTensors, TensorMetadata};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const FORMATS: [&str; 3] = ["safetensors", "gguf", "apr"];
const BROKEN: [&str; 3] = ["nan", "zeroed", "cut"];
const Q: &str = "model.layers.0.self_attn.q_proj.weight";

/// A tiny model: `good`, `nan` (one NaN), `zeroed` (one weight wiped) or `cut` (file cut short).
/// Every one of them carries an all-zero bias, which is legitimate.
fn model(dir: &Path, format: &str, kind: &str) -> PathBuf {
    let ramp = |n: usize| (0..n).map(|i| i as f32 * 0.013 - 0.3).collect::<Vec<f32>>();
    let mut q = ramp(64);
    match kind {
        "nan" => q[5] = f32::NAN,
        "zeroed" => q = vec![0.0; 64],
        _ => {}
    }
    let tensors = [
        ("model.embed_tokens.weight", vec![4, 8], ramp(32)),
        ("lm_head.weight", vec![4, 8], ramp(32)),
        ("model.norm.bias", vec![8], vec![0.0; 8]),
        (Q, vec![8, 8], q),
    ];
    let path = dir.join(format!("{kind}.{format}"));
    match format {
        "safetensors" => {
            let map: BTreeMap<_, _> = tensors
                .iter()
                .map(|(n, s, d)| ((*n).to_string(), (d.clone(), s.clone())))
                .collect();
            save_safetensors(&path, &map).expect("write safetensors");
        }
        "gguf" => {
            let list: Vec<GgufTensor> = tensors
                .iter()
                .map(|(n, s, d)| GgufTensor {
                    name: (*n).to_string(),
                    // GGUF writes a matrix as [columns, rows].
                    shape: s.iter().rev().map(|&x| x as u64).collect(),
                    dtype: GgmlType::F32,
                    data: d.iter().flat_map(|v| v.to_le_bytes()).collect(),
                })
                .collect();
            let mut out = Vec::new();
            export_tensors_to_gguf(&mut out, &list, &[]).expect("write gguf");
            std::fs::write(&path, out).expect("write");
        }
        _ => {
            let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
            for (n, s, d) in &tensors {
                writer.add_tensor_f32_owned(*n, s.clone(), d.clone());
            }
            let mut out = Vec::new();
            writer.write_to(&mut out).expect("write apr");
            std::fs::write(&path, out).expect("write");
        }
    }
    if kind == "cut" {
        let bytes = std::fs::read(&path).expect("read");
        std::fs::write(&path, &bytes[..bytes.len() - 200]).expect("cut");
    }
    path
}

/// Run `verdict` on a good and on every broken model of every format, and list the wrong answers.
fn wrong_answers(verdict: impl Fn(&Path) -> bool) -> Vec<String> {
    let dir = tempfile::tempdir().expect("dir");
    let mut wrong = Vec::new();
    for format in FORMATS {
        if !verdict(&model(dir.path(), format, "good")) {
            wrong.push(format!("good.{format} refused"));
        }
        for kind in BROKEN {
            if verdict(&model(dir.path(), format, kind)) {
                wrong.push(format!("{kind}.{format} passed"));
            }
        }
    }
    wrong
}

#[test]
fn lint_reads_the_tensor_data() {
    let wrong = wrong_answers(|p| super::lint::run(p, false, true, false).is_ok());
    assert!(wrong.is_empty(), "lint: {wrong:?}");
}

#[test]
fn verify_reads_the_tensor_data() {
    let wrong = wrong_answers(|p| super::eval::run_verify(p, true).is_ok());
    assert!(wrong.is_empty(), "verify: {wrong:?}");
}

#[test]
fn debug_health_reads_the_tensor_data() {
    for json in [false, true] {
        let wrong =
            wrong_answers(|p| super::debug::run(p, false, false, false, 8, json, false).is_ok());
        assert!(wrong.is_empty(), "debug json={json}: {wrong:?}");
    }
}

#[cfg(feature = "inference")]
#[test]
fn check_refuses_broken_data_before_any_forward_pass() {
    let dir = tempfile::tempdir().expect("dir");
    for format in FORMATS {
        for kind in BROKEN {
            let path = model(dir.path(), format, kind);
            let err = super::check::run(&path, true, false, false)
                .expect_err("broken model")
                .to_string();
            // The scan's verdict, not a loader that happened to want a config.json.
            let ours = err.contains("self-test failed") || err.contains("cannot be read whole");
            assert!(ours, "{kind}.{format}: {err}");
        }
    }
}

#[test]
fn canary_fails_a_model_with_a_nan() {
    use super::canary::{run, CanaryCommands};
    let dir = tempfile::tempdir().expect("dir");
    let canary = dir.path().join("canary.json");
    let create = |file: PathBuf, input: Option<PathBuf>| {
        run(CanaryCommands::Create {
            file: file.into(),
            input: input.map(Into::into),
            output: canary.clone().into(),
        })
    };
    let check = |file: PathBuf| {
        run(CanaryCommands::Check {
            file: file.into(),
            canary: canary.clone().into(),
        })
    };
    let good = model(dir.path(), "safetensors", "good");
    create(good.clone(), None).expect("create");
    check(good).expect("same model");
    for kind in BROKEN {
        assert!(
            check(model(dir.path(), "safetensors", kind)).is_err(),
            "{kind}"
        );
    }
}

#[test]
fn canary_refuses_an_input_it_would_not_run() {
    let dir = tempfile::tempdir().expect("dir");
    let good = model(dir.path(), "safetensors", "good");
    let canary = dir.path().join("canary.json");
    let err = super::canary::run(super::canary::CanaryCommands::Create {
        file: good.clone().into(),
        input: Some(good.into()),
        output: canary.clone().into(),
    })
    .expect_err("--input is not used");
    assert!(err.to_string().contains("--input"), "{err}");
    assert!(!canary.exists(), "refused before any work");
}

#[test]
fn the_scan_keeps_a_zero_bias_and_names_the_broken_tensor() {
    let dir = tempfile::tempdir().expect("dir");
    for format in FORMATS {
        let found = RosettaStone::new().data_errors(model(dir.path(), format, "good"));
        assert!(found.is_empty(), "{format}: {found:?}");
        for kind in ["nan", "zeroed"] {
            let found = RosettaStone::new().data_errors(model(dir.path(), format, kind));
            assert!(found.iter().all(|e| e.starts_with(Q)), "{found:?}");
            assert!(!found.is_empty(), "{kind}.{format}");
        }
    }
}

/// Write raw SafeTensors bytes by hand (8-byte LE header length, JSON header, tensor bytes).
fn write_raw_safetensors(
    path: &Path,
    entries: &[(&str, &str, &[usize], &[u8])],
    extend_end: Option<(&str, usize)>,
) {
    let mut header = BTreeMap::new();
    let mut raw = Vec::new();
    for &(name, dtype, shape, bytes) in entries {
        let start = raw.len();
        raw.extend_from_slice(bytes);
        let end = match extend_end {
            Some((target, extra)) if target == name => raw.len() + extra,
            _ => raw.len(),
        };
        header.insert(
            name.to_string(),
            TensorMetadata {
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                data_offsets: [start, end],
            },
        );
    }
    let json = serde_json::to_string(&header).expect("header json");
    let mut out = Vec::with_capacity(8 + json.len() + raw.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&raw);
    std::fs::write(path, out).expect("write safetensors");
}

/// Mixed-dtype SafeTensors fixture: finite F32 weights, I64 `position_ids` [1,8],
/// an all-zero I64 buffer `token_type_ids` [1,8], and an F64 weight `model.scale.weight` [8].
fn mixed_safetensors(dir: &Path, variant: &str) -> PathBuf {
    let ramp = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (i as f32 * 0.013 - 0.3).to_le_bytes())
            .collect()
    };
    let emb = ramp(32);
    let head = ramp(32);
    let q = ramp(64);
    let mut f64_vals = [-0.35_f64, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35];
    if variant == "f64_nan" {
        f64_vals[2] = f64::NAN;
    }
    let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zero_i64: Vec<u8> = [0_i64; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let pos_vals: &[i64] = if matches!(variant, "i64_past_eof" | "i64_bad_len") {
        &[0, 1, 2, 3]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7]
    };
    let pos_bytes: Vec<u8> = pos_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let extend_end = (variant == "i64_past_eof").then_some(("position_ids", 32));
    let path = dir.join(format!("{variant}.safetensors"));
    write_raw_safetensors(
        &path,
        &[
            ("model.embed_tokens.weight", "F32", &[4, 8], &emb),
            ("lm_head.weight", "F32", &[4, 8], &head),
            (Q, "F32", &[8, 8], &q),
            ("model.scale.weight", "F64", &[8], &f64_bytes),
            ("token_type_ids", "I64", &[1, 8], &zero_i64),
            ("position_ids", "I64", &[1, 8], &pos_bytes),
        ],
        extend_end,
    );
    path
}

#[test]
fn safetensors_with_i64_buffers_and_f64_weight_is_accepted() {
    use super::canary::{run, CanaryCommands};
    let dir = tempfile::tempdir().expect("dir");
    let path = mixed_safetensors(dir.path(), "sound");

    let errors = RosettaStone::new().data_errors(&path);
    assert!(
        errors.is_empty(),
        "sound mixed-dtype file refused: {errors:?}"
    );
    let report = RosettaStone::new().validate(&path).expect("validate");
    assert!(report.is_valid, "validation report invalid");
    assert!(
        report.all_zero_tensors.is_empty(),
        "integer buffer listed in all_zero_tensors: {:?}",
        report.all_zero_tensors
    );
    let pos_tv = report
        .tensors
        .iter()
        .find(|t| t.name == "position_ids")
        .expect("position_ids stats");
    assert_eq!(pos_tv.element_count, 8);
    assert_eq!(pos_tv.min, 0.0);
    assert_eq!(pos_tv.max, 7.0);
    assert!(
        RosettaStone::new()
            .load_tensor_f32(&path, "position_ids")
            .is_err(),
        "load_tensor_f32 must stay unchanged and refuse I64"
    );

    super::lint::run(&path, false, true, false).expect("lint");
    for json in [false, true] {
        super::debug::run(&path, false, false, false, 8, json, false).expect("debug health");
    }
    super::eval::run_verify(&path, true).expect("eval verify");
    let canary_path = dir.path().join("canary.json");
    run(CanaryCommands::Create {
        file: path.clone().into(),
        input: None,
        output: canary_path.clone().into(),
    })
    .expect("canary create");
    let canary_json = std::fs::read_to_string(&canary_path).expect("read canary");
    let canary: super::canary::CanaryData =
        serde_json::from_str(&canary_json).expect("parse canary");
    let pos_mean = canary.tensors["position_ids"].mean;
    assert!(
        (pos_mean - 3.5).abs() < 1e-6,
        "position_ids mean={pos_mean}"
    );
    let scale_mean = canary.tensors["model.scale.weight"].mean;
    assert!(
        scale_mean.abs() < 1e-6,
        "model.scale.weight mean={scale_mean}"
    );
    run(CanaryCommands::Check {
        file: path.into(),
        canary: canary_path.into(),
    })
    .expect("canary check");
}

#[test]
fn safetensors_f64_nan_and_malformed_i64_are_refused() {
    use super::canary::{run, CanaryCommands};
    let dir = tempfile::tempdir().expect("dir");
    for variant in ["f64_nan", "i64_past_eof", "i64_bad_len"] {
        let path = mixed_safetensors(dir.path(), variant);
        let errors = RosettaStone::new().data_errors(&path);
        assert!(
            !errors.is_empty(),
            "{variant}: data_errors should be non-empty"
        );
        assert!(
            super::lint::run(&path, false, true, false).is_err(),
            "{variant}: lint should refuse"
        );
        for json in [false, true] {
            assert!(
                super::debug::run(&path, false, false, false, 8, json, false).is_err(),
                "{variant}: debug json={json} should refuse"
            );
        }
        assert!(
            super::eval::run_verify(&path, true).is_err(),
            "{variant}: eval verify should refuse"
        );
        assert!(
            run(CanaryCommands::Create {
                file: path.into(),
                input: None,
                output: dir.path().join(format!("{variant}.json")).into(),
            })
            .is_err(),
            "{variant}: canary create should refuse"
        );
    }
}

#[test]
fn widened_safetensors_handles_f64_extremes_and_all_integer_dtypes() {
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join("dtypes.safetensors");
    let f64_vals = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e300_f64,
        -1e300_f64,
        1e-300_f64,
        -1e-300_f64,
        0.0_f64,
    ];
    let f64_b: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i64_b: Vec<u8> = [-7_i64, 42].iter().flat_map(|v| v.to_le_bytes()).collect();
    let u64_b: Vec<u8> = [0_u64, 99].iter().flat_map(|v| v.to_le_bytes()).collect();
    let i32_b: Vec<u8> = [-5_i32, 12].iter().flat_map(|v| v.to_le_bytes()).collect();
    let u32_b: Vec<u8> = [0_u32, 17].iter().flat_map(|v| v.to_le_bytes()).collect();
    let i16_b: Vec<u8> = [-3_i16, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
    let u16_b: Vec<u8> = [0_u16, 512].iter().flat_map(|v| v.to_le_bytes()).collect();
    let i8_b = [(-4_i8).to_le_bytes()[0], 7_i8.to_le_bytes()[0]];
    let u8_b = [0_u8, 255];
    let bool_b = [0_u8, 1, 2];
    let bad_b = [0_u8, 1];
    write_raw_safetensors(
        &path,
        &[
            ("t_f64", "F64", &[8], &f64_b),
            ("t_i64", "I64", &[2], &i64_b),
            ("t_u64", "U64", &[2], &u64_b),
            ("t_i32", "I32", &[2], &i32_b),
            ("t_u32", "U32", &[2], &u32_b),
            ("t_i16", "I16", &[2], &i16_b),
            ("t_u16", "U16", &[2], &u16_b),
            ("t_i8", "I8", &[2], &i8_b),
            ("t_u8", "U8", &[2], &u8_b),
            ("t_bool", "BOOL", &[3], &bool_b),
            ("t_bad", "F8_E4M3", &[2], &bad_b),
        ],
        None,
    );
    let mapped = MappedSafeTensors::open(&path).expect("open");
    let (v, is_int) = mapped.get_tensor_widened("t_f64").expect("f64");
    assert!(!is_int);
    assert!(v[0].is_nan());
    assert_eq!(v[1], f32::INFINITY);
    assert_eq!(v[2], f32::NEG_INFINITY);
    assert_eq!(v[3], f32::MAX);
    assert_eq!(v[4], -f32::MAX);
    assert!(v[5] > 0.0 && v[5].is_finite());
    assert!(v[6] < 0.0 && v[6].is_finite());
    assert_eq!(v[7], 0.0);

    for (name, expected) in [
        ("t_i64", vec![-7.0, 42.0]),
        ("t_u64", vec![0.0, 99.0]),
        ("t_i32", vec![-5.0, 12.0]),
        ("t_u32", vec![0.0, 17.0]),
        ("t_i16", vec![-3.0, 9.0]),
        ("t_u16", vec![0.0, 512.0]),
        ("t_i8", vec![-4.0, 7.0]),
        ("t_u8", vec![0.0, 255.0]),
        ("t_bool", vec![0.0, 1.0, 1.0]),
    ] {
        let (vals, is_int) = mapped.get_tensor_widened(name).expect(name);
        assert!(is_int, "{name}");
        assert_eq!(vals, expected, "{name}");
    }
    assert!(mapped.get_tensor("t_i64").is_err(), "get_tensor unchanged");
    assert!(
        mapped.get_tensor_widened("t_bad").is_err(),
        "unsupported dtype"
    );
}

#[test]
fn apr_cli_commands_example_has_no_canary_create_input_flag() {
    let src = include_str!("../../../aprender-core/examples/apr_cli_commands.rs");
    assert!(
        src.lines().any(|l| l.contains("canary create")),
        "example should still mention canary create"
    );
    for (i, line) in src.lines().enumerate() {
        assert!(
            !(line.contains("canary create") && line.contains("--input")),
            "apr_cli_commands.rs line {} passes --input to canary create: {line}",
            i + 1
        );
    }
}
