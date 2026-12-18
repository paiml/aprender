use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::format::converter::{
    quantize_q4_k_matrix, quantize_q4_k_matrix_parallel, streaming_quantize_gguf_to_q4k,
};
use crate::format::v2::AprV2Reader;

fn write_f32_gguf(path: &Path, arch: &str, tensors: &[(&str, &[u64], &[f32])]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
    let k = b"general.architecture";
    hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    hdr.extend_from_slice(arch.as_bytes());
    let mut off = 0u64;
    for (name, dims, vals) in tensors {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&off.to_le_bytes());
        off += (vals.len() * 4) as u64;
    }
    let aligned = (hdr.len() + 31) & !31;
    hdr.resize(aligned, 0);
    let mut f = File::create(path).expect("create gguf");
    f.write_all(&hdr).expect("write hdr");
    for (_, _, vals) in tensors {
        for &v in *vals {
            f.write_all(&v.to_le_bytes()).expect("write f32");
        }
    }
}

#[test]
fn quantize_q4_k_matrix_parallel_is_byte_identical_to_serial() {
    let rows = 260usize;
    let cols = 300usize; // > 65536 elems & non-256-aligned row width
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.0013).sin() * 0.5)
        .collect();
    let serial = quantize_q4_k_matrix(&data, &[rows, cols]);
    let parallel = quantize_q4_k_matrix_parallel(&data, &[rows, cols]);
    assert_eq!(parallel, serial, "parallel Q4_K must be byte-identical to serial");
}

#[test]
fn quantize_q4_k_matrix_parallel_3d_matches_serial() {
    let shape = [4usize, 256, 70]; // 71680 elems > 65536, 3D falls back to flat Q4_K
    let data: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|i| ((i as f32) * 0.0017).cos() * 0.5)
        .collect();
    let serial = quantize_q4_k_matrix(&data, &shape);
    let parallel = quantize_q4_k_matrix_parallel(&data, &shape);
    assert_eq!(parallel, serial, "3D tensor Q4_K must be byte-identical to serial");
}

#[test]
fn streaming_quantize_gguf_to_q4k_writes_valid_apr_v2() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("in.gguf");
    let out_apr = dir.path().join("out.apr");
    let w_data: Vec<f32> = (0..256 * 256)
        .map(|i| ((i as f32) * 0.003).cos() * 0.25)
        .collect();
    let norm_data: Vec<f32> = vec![1.0; 256];
    write_f32_gguf(
        &in_gguf,
        "qwen4exp",
        &[
            ("blk.0.attn_q.weight", &[256, 256], &w_data),
            ("blk.0.attn_norm.weight", &[256], &norm_data),
        ],
    );

    let count = streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("streaming gguf q4k");
    assert_eq!(count, 2);

    let apr_bytes = std::fs::read(&out_apr).expect("read out apr");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse out apr");
    assert_eq!(reader.metadata().architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(reader.metadata().rope_type, Some(2));
    assert_eq!(
        reader.metadata().custom.get("model.architecture").and_then(|v| v.as_str()),
        Some("qwen4exp")
    );
    assert_eq!(reader.tensor_names().len(), 2);
}

#[test]
fn streaming_quantize_gguf_keeps_token_embd_and_output_f32() {
    let dir = tempfile::tempdir().expect("tempdir");
    let in_gguf = dir.path().join("embd.gguf");
    let out_apr = dir.path().join("embd.apr");
    let vals: Vec<f32> = (0..16 * 32).map(|i| (i as f32) * 0.01).collect();
    write_f32_gguf(
        &in_gguf,
        "qwen4exp",
        &[
            ("token_embd.weight", &[16, 32], &vals),
            ("output.weight", &[16, 32], &vals),
        ],
    );
    assert_eq!(streaming_quantize_gguf_to_q4k(&in_gguf, &out_apr).expect("q4k"), 2);
    let apr_bytes = std::fs::read(&out_apr).expect("read");
    let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse");
    for name in ["token_embd.weight", "output.weight"] {
        assert_eq!(
            reader.get_tensor(name).expect("tensor").dtype,
            crate::format::v2::TensorDType::F32,
            "{name} must stay F32"
        );
    }
}
