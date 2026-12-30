//! Falsifier: a tensor the reader cannot decode must FAIL validation, not vanish.
//!
//! Dogfooding `cargo install aprender` 0.63.0 found that `apr validate` reported a
//! corrupt GGUF as `VALID: 338 tensors checked, 0 contract violations` with exit 0,
//! while `apr tensors` counted **339** on the same file and `inspect`, `debug`,
//! `tree` and `diff` all rejected it with
//! `Tensor 'output_norm.weight' data exceeds file size`.
//!
//! All three `validate_*` paths wrote `if let Ok(data) = reader.get_tensor(..)` and
//! silently dropped the tensor on the else branch, then reported
//! `tensor_count: tensors.len()` — the count of what SURVIVED. The gate was
//! arithmetically incapable of failing on that corruption class, because the
//! evidence was removed from the denominator before the comparison.
//!
//! This drives the real `RosettaStone::validate` over a real file on disk. The
//! SafeTensors format is used because it can be hand-written here without a
//! writer dependency; the defect and the fix are identical across GGUF, APR and
//! SafeTensors, which share `unreadable_tensor_validation`.

use super::super::*;

/// Write a SafeTensors file whose header declares two tensors: one readable and
/// entirely healthy, one whose declared extent runs a megabyte past EOF.
///
/// `good` carries real non-zero values on purpose. If it were zeros the file
/// would fail the all-zeros data-quality gate and the test would pass for the
/// wrong reason — the whole point is that the ONLY thing wrong with this file is
/// the tensor that cannot be read.
fn write_file_with_unreadable_tensor() -> std::path::PathBuf {
    use std::io::Write;

    let path = unique_temp_path("unreadable_tensor", "safetensors");
    let header = concat!(
        r#"{"good":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"#,
        r#""overrun":{"dtype":"F32","shape":[4],"data_offsets":[16,1048576]}}"#
    );
    let mut header = header.as_bytes().to_vec();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }

    let mut f = std::fs::File::create(&path).expect("create fixture");
    f.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write header len");
    f.write_all(&header).expect("write header");
    for v in [1.5f32, -2.25, 3.0, 0.75] {
        f.write_all(&v.to_le_bytes()).expect("write good tensor");
    }
    // Only 16 bytes of padding — nowhere near the 1 MiB `overrun` declares.
    f.write_all(&[0u8; 16]).expect("write padding");
    path
}

#[test]
fn a_tensor_that_cannot_be_read_fails_validation() {
    let path = write_file_with_unreadable_tensor();
    let report = RosettaStone::new().validate(&path).expect("validate ran");
    let _ = std::fs::remove_file(&path);

    assert!(
        !report.passed(),
        "a file with an undecodable tensor must not validate.\n\
         got: {}\n\
         0.63.0 reported `VALID: 1 tensors checked, 0 contract violations` here, \
         with exit 0, by dropping the unreadable tensor before counting.",
        report.summary()
    );
}

#[test]
fn the_reported_tensor_count_includes_the_unreadable_tensor() {
    let path = write_file_with_unreadable_tensor();
    let report = RosettaStone::new().validate(&path).expect("validate ran");
    let _ = std::fs::remove_file(&path);

    // This is the assertion that makes the defect unrepresentable rather than
    // merely fixed: the count must be what the FILE declares, not what happened
    // to decode. A dropped tensor cannot be invisible if the count still sees it.
    assert_eq!(
        report.tensor_count, 2,
        "header declares 2 tensors, so validate must report 2, not the number \
         that decoded. summary: {}",
        report.summary()
    );
    assert_eq!(
        report.failed_tensor_count, 1,
        "exactly one tensor is undecodable. summary: {}",
        report.summary()
    );
}

#[test]
fn the_failure_names_the_tensor_and_says_why() {
    let path = write_file_with_unreadable_tensor();
    let report = RosettaStone::new().validate(&path).expect("validate ran");
    let _ = std::fs::remove_file(&path);

    let failed: Vec<&TensorValidation> = report.tensors.iter().filter(|t| !t.is_valid).collect();
    assert_eq!(failed.len(), 1, "expected exactly one failing tensor");
    assert_eq!(
        failed[0].name, "overrun",
        "the failing tensor must be the unreadable one, not a bystander"
    );
    assert!(
        failed[0]
            .failures
            .iter()
            .any(|f| f.contains("could not be read")),
        "the failure should say the data could not be read, got {:?}",
        failed[0].failures
    );

    // And the healthy tensor must still be reported as healthy — the fix must not
    // turn one bad tensor into a blanket condemnation of the file.
    let good = report
        .tensors
        .iter()
        .find(|t| t.name == "good")
        .expect("good tensor present in the report");
    assert!(
        good.is_valid,
        "the readable, healthy tensor must still pass: {:?}",
        good.failures
    );
}

/// Tensors validated side by side give the report of the plain loop: same order, same
/// numbers, same totals.
#[test]
fn parallel_validation_reports_what_one_tensor_at_a_time_does() {
    use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufReader, GgufTensor};
    use crate::format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer, TensorDType};
    use crate::format::AprV2DequantExt;
    use crate::serialization::safetensors::{save_safetensors, MappedSafeTensors};
    use std::collections::BTreeMap;

    let tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = (0..40usize)
        .map(|i| {
            let (rows, cols) = (1 + i % 5, 40 + 7 * i);
            let mut data: Vec<f32> = (0..rows * cols)
                .map(|k| ((k * (i + 1)) as f32 * 0.13).sin() * 0.05)
                .collect();
            match i {
                7 => data[3] = f32::NAN,
                11 => data[5] = f32::NEG_INFINITY,
                13 => data.fill(0.0),
                _ => {}
            }
            (
                format!("model.layers.{i}.mlp.up_proj.weight"),
                (data, vec![rows, cols]),
            )
        })
        .collect();
    let bytes = |data: &[f32]| -> Vec<u8> { data.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let dir = tempfile::tempdir().expect("tempdir");
    let rosetta = RosettaStone::new();

    let summary = |tensors: Vec<TensorValidation>, format, path: &std::path::Path| {
        let mut report = ValidationReport {
            format,
            file_path: path.display().to_string(),
            is_valid: true,
            tensor_count: 0,
            failed_tensor_count: 0,
            total_nan_count: 0,
            total_inf_count: 0,
            all_zero_tensors: Vec::new(),
            tensors: Vec::new(),
            duration_ms: 0,
        };
        for tv in tensors {
            report.tensor_count += 1;
            report.failed_tensor_count += usize::from(!tv.is_valid);
            report.is_valid &= tv.is_valid;
            report.total_nan_count += tv.nan_count;
            report.total_inf_count += tv.inf_count;
            if tv.is_all_zeros() {
                report.all_zero_tensors.push(tv.name.clone());
            }
            report.tensors.push(tv);
        }
        assert!(!report.is_valid && report.tensor_count >= 40);
        assert_eq!((report.total_nan_count, report.total_inf_count), (1, 1));
        assert_eq!(report.all_zero_tensors.len(), 1);
        format!("{report:?}")
    };

    // GGUF
    let path = dir.path().join("m.gguf");
    let gguf: Vec<GgufTensor> = tensors
        .iter()
        .map(|(name, (data, shape))| GgufTensor {
            name: name.clone(),
            shape: shape.iter().rev().map(|&d| d as u64).collect(),
            dtype: GgmlType::F32,
            data: bytes(data),
        })
        .collect();
    let mut out = Vec::new();
    export_tensors_to_gguf(&mut out, &gguf, &[]).expect("write GGUF");
    std::fs::write(&path, out).expect("write");
    let reader = GgufReader::from_file(&path).expect("read");
    let serial = reader
        .tensors
        .iter()
        .map(|t| {
            let (data, _) = reader.get_tensor_f32(&t.name).expect("decode");
            rosetta.compute_tensor_validation(&t.name, &data)
        })
        .collect();
    let report = rosetta.validate_gguf(&path).expect("validate");
    assert_eq!(
        format!("{report:?}"),
        summary(serial, FormatType::Gguf, &path)
    );

    // SafeTensors
    let path = dir.path().join("m.safetensors");
    save_safetensors(&path, &tensors).expect("write");
    let mapped = MappedSafeTensors::open(&path).expect("open");
    let serial = mapped
        .tensor_names()
        .into_iter()
        .map(|name| {
            let data = mapped.get_tensor(name).expect("decode");
            rosetta.compute_tensor_validation(name, &data)
        })
        .collect();
    let report = rosetta.validate_safetensors(&path).expect("validate");
    assert_eq!(
        format!("{report:?}"),
        summary(serial, FormatType::SafeTensors, &path)
    );

    // APR, with one tensor whose bytes do not fill its shape
    let path = dir.path().join("m.apr");
    let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
    for (name, (data, shape)) in &tensors {
        writer.add_tensor(name, TensorDType::F32, shape.clone(), bytes(data));
    }
    writer.add_tensor("a.cut.weight", TensorDType::F32, vec![4, 4], vec![0; 8]);
    std::fs::write(&path, writer.write().expect("write")).expect("write");
    let reader = AprV2Reader::from_bytes(&std::fs::read(&path).expect("read")).expect("parse");
    let serial = reader
        .tensor_index()
        .iter()
        .map(|entry| match entry.check_size() {
            Err(e) => RosettaStone::unreadable_tensor_validation(&entry.name, &e.to_string()),
            Ok(()) => rosetta.compute_tensor_validation_with_shape(
                &entry.name,
                &reader.get_tensor_as_f32(&entry.name).expect("decode"),
                &entry.shape,
            ),
        })
        .collect();
    let report = rosetta.validate_apr(&path).expect("validate");
    assert_eq!(
        format!("{report:?}"),
        summary(serial, FormatType::Apr, &path)
    );
}

/// The groups that bound memory cover every tensor once, in order, whatever the sizes.
#[test]
fn validation_groups_cover_every_tensor_in_order() {
    let limit = RosettaStone::ELEMENTS_IN_FLIGHT;
    for sizes in [
        vec![],
        vec![0; 5],
        vec![limit, limit, 1, usize::MAX, usize::MAX, 1, limit / 2, limit / 2, 1],
    ] {
        let seen = RosettaStone::validate_each(sizes.iter().copied(), |i| {
            RosettaStone::unreadable_tensor_validation(&i.to_string(), "")
        });
        let names: Vec<String> = seen.into_iter().map(|t| t.name).collect();
        let want: Vec<String> = (0..sizes.len()).map(|i| i.to_string()).collect();
        assert_eq!(names, want);
    }
}
