//! Every command that says a model is sound has to read its tensor data first (#6532).

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor};
use aprender::format::rosetta::RosettaStone;
use aprender::format::v2::{AprV2Metadata, AprV2Writer};
use aprender::serialization::safetensors::save_safetensors;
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
fn fingerprint_sees_a_wiped_tensor() {
    let dir = tempfile::tempdir().expect("dir");
    let good = model(dir.path(), "safetensors", "good");
    let zeroed = model(dir.path(), "safetensors", "zeroed");
    for strict in [false, true] {
        super::rosetta::run_validate_stats(&good, Some(&good), None, 5.0, strict, true)
            .expect("same model");
        super::rosetta::run_validate_stats(&zeroed, Some(&good), None, 5.0, strict, true)
            .expect_err("zeroed against good");
    }
    super::rosetta::run_fingerprint(&good, Some(&zeroed), None, None, false, true)
        .expect_err("fingerprint diff");
}

#[test]
fn diff_that_compares_nothing_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let good = model(dir.path(), "safetensors", "good");
    let err = super::diff::run(&good, &good, false, true, Some("nomatch"), 10, false, true)
        .expect_err("nothing compared");
    assert!(err.to_string().contains("no tensor"), "{err}");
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
