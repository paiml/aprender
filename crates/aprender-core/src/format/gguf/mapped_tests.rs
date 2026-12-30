use super::*;
use crate::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};

/// A small GGUF with float and quantized tensors, one of them cut short, a vocabulary, and
/// a key outside the metadata allowlist.
fn sample_gguf() -> Vec<u8> {
    let bytes = |n: usize| -> Vec<u8> { (0..n).map(|i| (i * 37 + 11) as u8).collect() };
    let tensor = |name: &str, shape: Vec<u64>, dtype, n| GgufTensor {
        name: name.to_string(),
        shape,
        dtype,
        data: bytes(n),
    };
    let tensors = [
        tensor("f32", vec![5, 3], GgmlType::F32, 60),
        tensor("f16", vec![7], GgmlType::F16, 14),
        tensor("q8_0", vec![64], GgmlType::Q8_0, 68),
        tensor("q4_k", vec![256, 2], GgmlType::Q4K, 288),
        tensor("one", vec![1], GgmlType::F32, 4),
        // Declares more data than the file holds: the last tensor overruns the end.
        tensor("short", vec![64], GgmlType::F32, 12),
    ];
    let metadata = [
        (
            "general.architecture".to_string(),
            GgufValue::String("qwen2".into()),
        ),
        ("qwen2.block_count".to_string(), GgufValue::Uint32(2)),
        ("qwen35.other".to_string(), GgufValue::Float32(f32::NAN)),
        (
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::ArrayString((0..9).map(|i| format!("t{i}")).collect()),
        ),
    ];
    let mut out = Vec::new();
    export_tensors_to_gguf(&mut out, &tensors, &metadata).expect("export");
    out
}

/// Everything a reader knows, NaN included, as comparable text.
fn header_text(r: &GgufReader) -> String {
    format!(
        "{} {} {} {:?} {:?} {:?}",
        r.version, r.tensor_count, r.data_offset, r.tensors, r.metadata, r.display_only_metadata
    )
}

fn tensor_text(result: Result<(Vec<f32>, Vec<usize>)>) -> String {
    match result {
        Ok((data, shape)) => {
            let bits: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
            format!("{bits:?} {shape:?}")
        }
        Err(e) => format!("error {e}"),
    }
}

/// `MappedGguf` and the whole-file reader must agree on header, tensors and error text.
fn assert_same_as_whole_file(path: &Path) {
    for keep_all in [false, true] {
        let (mapped, whole) = if keep_all {
            (
                MappedGguf::open_full(path),
                GgufReader::from_file_full(path),
            )
        } else {
            (MappedGguf::open(path), GgufReader::from_file(path))
        };
        match (mapped, whole) {
            (Ok(mapped), Ok(whole)) => {
                assert_eq!(header_text(mapped.reader()), header_text(&whole));
                assert_eq!(mapped.raw(), whole.data.as_slice());
                let names = whole.tensors.iter().map(|t| t.name.as_str());
                for name in names.chain(["absent"]) {
                    assert_eq!(
                        tensor_text(mapped.get_tensor_f32(name)),
                        tensor_text(whole.get_tensor_f32(name)),
                        "tensor {name}"
                    );
                }
                assert_eq!(header_text(&mapped.into_reader()), header_text(&whole));
            }
            (Err(mapped), Err(whole)) => assert_eq!(mapped.to_string(), whole.to_string()),
            (mapped, whole) => panic!(
                "mapped ok={} but whole-file ok={}",
                mapped.is_ok(),
                whole.is_ok()
            ),
        }
    }
}

#[test]
fn mapped_gguf_matches_whole_file_reader() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, sample_gguf()).expect("write");
    assert_same_as_whole_file(&path);
    let mapped = MappedGguf::open(&path).expect("open");
    assert!(mapped.map.is_some(), "a regular file must be mapped");
    assert!(
        mapped.reader().data.is_empty(),
        "the payload must not be copied"
    );
    assert!(mapped.get_tensor_f32("q4_k").is_ok());
    assert!(mapped.get_tensor_f32("short").is_err());
}

#[test]
fn mapped_gguf_matches_whole_file_reader_on_damaged_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("m.gguf");
    let good = sample_gguf();
    // Every truncation, the empty file included.
    for len in 0..good.len() {
        std::fs::write(&path, &good[..len]).expect("write");
        assert_same_as_whole_file(&path);
    }
    // One damaged byte anywhere in the header: bad magic, counts, types, lengths.
    let header_len = GgufReader::from_slice_header(&good, false)
        .expect("parse")
        .data_offset;
    for at in 0..header_len {
        let mut bad = good.clone();
        bad[at] ^= 0xFF;
        std::fs::write(&path, &bad).expect("write");
        assert_same_as_whole_file(&path);
    }
}

#[test]
fn mapped_gguf_matches_whole_file_reader_on_unreadable_paths() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert_same_as_whole_file(&dir.path().join("missing.gguf"));
    assert_same_as_whole_file(dir.path());
}
