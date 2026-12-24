use super::*;
use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufReader, GgufTensor};
use crate::format::rosetta::RosettaStone;
use crate::format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use crate::format::AprV2DequantExt;
use crate::serialization::safetensors::save_safetensors;
use std::collections::BTreeMap;

const NAMES: [&str; 5] = ["b.f32", "a.f16", "c.q8", "d.q4k", "absent"];

fn values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37).sin() * 0.5 - 0.1)
        .collect()
}

fn write_gguf(path: &Path) {
    let raw = |n: usize| -> Vec<u8> { (0..n).map(|i| (i * 31 + 7) as u8).collect() };
    let tensor = |name: &str, shape: Vec<u64>, dtype, n| GgufTensor {
        name: name.to_string(),
        shape,
        dtype,
        data: raw(n),
    };
    let tensors = [
        tensor("b.f32", vec![6, 3], GgmlType::F32, 72),
        tensor("a.f16", vec![9], GgmlType::F16, 18),
        tensor("c.q8", vec![32, 2], GgmlType::Q8_0, 68),
        tensor("d.q4k", vec![256], GgmlType::Q4K, 144),
    ];
    let mut out = Vec::new();
    export_tensors_to_gguf(&mut out, &tensors, &[]).expect("export");
    std::fs::write(path, out).expect("write gguf");
}

fn write_apr(path: &Path) {
    let mut w = AprV2Writer::new(AprV2Metadata::default());
    w.add_f32_tensor("b.f32", vec![6, 3], &values(18));
    w.add_f16_tensor("a.f16", vec![9], &values(9));
    w.add_q8_tensor("c.q8", vec![32, 2], &values(64));
    w.add_q4k_raw_tensor(
        "d.q4k",
        vec![256],
        trueno_quant::quantize_q4_k(&values(256)),
    );
    std::fs::write(path, w.write().expect("serialize")).expect("write apr");
}

fn write_safetensors(path: &Path) {
    let mut t = BTreeMap::new();
    t.insert("b.f32".to_string(), (values(18), vec![6, 3]));
    t.insert("a.f16".to_string(), (values(9), vec![9]));
    save_safetensors(path, &t).expect("write safetensors");
}

/// What `RosettaStone::load_tensor_f32` did before `TensorLoader`: open, parse and drop the
/// whole file for one tensor.
fn load_reopening(path: &Path, name: &str) -> Result<Vec<f32>> {
    match FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))? {
        FormatType::Gguf => {
            let reader = GgufReader::from_file(path)?;
            let (data, _shape) =
                reader
                    .get_tensor_f32(name)
                    .map_err(|e| AprenderError::FormatError {
                        message: format!("Failed to load GGUF tensor '{name}': {e}"),
                    })?;
            Ok(data)
        }
        FormatType::SafeTensors => MappedSafeTensors::open(path)
            .map_err(|e| AprenderError::FormatError {
                message: format!("SafeTensors open failed: {e}"),
            })?
            .get_tensor(name)
            .map_err(|e| AprenderError::FormatError {
                message: format!("Failed to load SafeTensors tensor '{name}': {e}"),
            }),
        FormatType::Apr => {
            let bytes = std::fs::read(path).map_err(AprenderError::Io)?;
            AprV2Reader::from_bytes(&bytes)
                .map_err(|e| AprenderError::FormatError {
                    message: format!("APR parse failed: {e}"),
                })?
                .get_tensor_as_f32(name)
                .ok_or_else(|| AprenderError::FormatError {
                    message: format!("Tensor '{name}' not found in APR file"),
                })
        }
    }
}

fn text(result: Result<Vec<f32>>) -> String {
    match result {
        Ok(data) => format!("{:?}", data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
        Err(e) => format!("error {e}"),
    }
}

fn assert_loader_matches(path: &Path) {
    let mut loader = TensorLoader::new(path);
    let rosetta = RosettaStone::new();
    // Twice, the second time backwards: a read must not depend on the ones before it.
    for name in NAMES.iter().chain(NAMES.iter().rev()) {
        let expected = text(load_reopening(path, name));
        assert_eq!(text(loader.load_f32(name)), expected, "loader {name}");
        assert_eq!(
            text(rosetta.load_tensor_f32(path, name)),
            expected,
            "one-shot {name}"
        );
    }
}

#[test]
fn tensor_loader_matches_reopening_per_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let writers: [(&str, fn(&Path)); 3] = [
        ("m.gguf", write_gguf),
        ("m.apr", write_apr),
        ("m.safetensors", write_safetensors),
    ];
    for (file, write) in writers {
        let path = dir.path().join(file);
        write(&path);
        assert!(load_reopening(&path, "b.f32").is_ok(), "{file} fixture");
        assert_loader_matches(&path);

        // Truncations: inside the magic, the header, and the payload.
        let good = std::fs::read(&path).expect("read");
        for len in [3, 30, 70, good.len() / 2, good.len() - 5] {
            std::fs::write(&path, &good[..len]).expect("truncate");
            assert_loader_matches(&path);
        }
    }
    assert_loader_matches(&dir.path().join("missing.gguf"));
    assert_loader_matches(&dir.path().join("missing.unknown"));
}

#[test]
fn tensor_loader_retries_the_open_after_a_failure() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("late.gguf");
    let mut loader = TensorLoader::new(&path);
    assert!(loader.load_f32("b.f32").is_err());
    write_gguf(&path);
    assert_eq!(loader.load_f32("b.f32").expect("load").len(), 18);
    assert!(loader.opened.is_some(), "the open file must be kept");
}
