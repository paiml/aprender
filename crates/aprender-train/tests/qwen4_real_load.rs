//! G9 S1 (#8892): tensor reads from a split GGUF set, built with the aprender writer.
#![cfg(feature = "realizar")]

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
use entrenar::transformer::qwen4_real_load::{read_either, read_f32, read_quant};
use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
use std::fs::File;
use std::path::PathBuf;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_tensor(name: &str, values: &[f32]) -> GgufTensor {
    GgufTensor {
        name: name.to_string(),
        shape: vec![values.len() as u64],
        dtype: GgmlType::F32,
        data: f32_bytes(values),
    }
}

/// One Q8_0 block row of 32 values: f16 scale 0.5 (bits 0x3800) then 32 int8 quants.
fn q8_0_row() -> (Vec<u8>, Vec<f32>) {
    let mut bytes = vec![0x00, 0x38];
    let mut expect = Vec::new();
    for i in 0..32i32 {
        let q = (i - 16) as i8;
        bytes.push(q as u8);
        expect.push(f32::from(q) * 0.5);
    }
    (bytes, expect)
}

fn write_shard(path: &PathBuf, split_no: u32, total: u32, tensors: &[GgufTensor]) {
    let meta = vec![
        ("split.no".to_string(), GgufValue::Uint32(split_no)),
        ("split.count".to_string(), GgufValue::Uint32(2)),
        ("split.tensors.count".to_string(), GgufValue::Uint32(total)),
    ];
    let mut file = File::create(path).expect("create shard");
    export_tensors_to_gguf(&mut file, tensors, &meta).expect("export shard");
}

/// Writes shard 0 and shard 1 of a two-shard split set into `dir` and opens it.
fn open_set(
    dir: &tempfile::TempDir,
    shard0: &[GgufTensor],
    shard1: &[GgufTensor],
) -> Result<Qwen4SplitReader, String> {
    let total = (shard0.len() + shard1.len()) as u32;
    let paths = [dir.path().join("s-00001.gguf"), dir.path().join("s-00002.gguf")];
    write_shard(&paths[0], 0, total, shard0);
    write_shard(&paths[1], 1, total, shard1);
    Qwen4SplitReader::open(&paths).map_err(|e| e.to_string())
}

#[test]
fn f32_round_trips_exactly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = [0.1f32, -2.5, 1e-7, f32::MAX];
    let reader =
        open_set(&dir, &[f32_tensor("blk.0.ssm_norm.weight", &values)], &[]).expect("open");
    let got = read_f32(&reader, "blk.0.ssm_norm.weight").expect("read_f32");
    let bits: Vec<u32> = got.iter().map(|v: &f32| v.to_bits()).collect();
    let want: Vec<u32> = values.iter().map(|v: &f32| v.to_bits()).collect();
    assert_eq!(bits, want);
}

#[test]
fn q8_0_round_trips_within_tolerance_through_qmat() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (bytes, expect) = q8_0_row();
    let q8 = GgufTensor {
        name: "blk.0.ffn_up.weight".into(),
        shape: vec![32],
        dtype: GgmlType::Q8_0,
        data: bytes,
    };
    let reader = open_set(&dir, &[q8], &[]).expect("open");
    let quant = read_quant(&reader, "blk.0.ffn_up.weight").expect("read_quant");
    let row: Vec<f32> = quant.qmat().expect("qmat").row(0).expect("row 0");
    assert_eq!(row.len(), 32);
    for (got, want) in row.iter().zip(&expect) {
        let (got, want): (f32, f32) = (*got, *want);
        assert!((got - want).abs() <= 1e-2, "got {got}, want {want}");
    }
}

#[test]
fn read_either_reads_merged_and_stacks_split_pair() {
    let merged = [1.0f32, 2.0, 3.0];
    let top = [4.0f32, 5.0, 6.0];
    let bottom = [7.0f32, 8.0, 9.0];
    let dir = tempfile::tempdir().expect("tempdir");
    let reader = open_set(&dir, &[f32_tensor("blk.0.ssm_beta_alpha.weight", &merged)], &[])
        .expect("open merged");
    let got =
        read_either(&reader, 0, "ssm_beta_alpha.weight", ["ssm_beta.weight", "ssm_alpha.weight"])
            .expect("merged");
    assert_eq!(got, merged.to_vec());

    let dir2 = tempfile::tempdir().expect("tempdir");
    let reader2 = open_set(
        &dir2,
        &[f32_tensor("blk.0.ssm_beta.weight", &top)],
        &[f32_tensor("blk.0.ssm_alpha.weight", &bottom)],
    )
    .expect("open split");
    let stacked =
        read_either(&reader2, 0, "ssm_beta_alpha.weight", ["ssm_beta.weight", "ssm_alpha.weight"])
            .expect("split");
    assert_eq!(stacked, [top, bottom].concat());
}

#[test]
fn read_f32_refuses_a_quantized_dtype_naming_the_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (bytes, _) = q8_0_row();
    let q8 = GgufTensor {
        name: "blk.0.ffn_up.weight".into(),
        shape: vec![32],
        dtype: GgmlType::Q8_0,
        data: bytes,
    };
    let reader = open_set(&dir, &[q8], &[]).expect("open");
    let err = read_f32(&reader, "blk.0.ffn_up.weight").expect_err("Q8_0 is not F32");
    let msg = err.to_string();
    assert!(msg.contains("blk.0.ffn_up.weight") && msg.contains("unsupported dtype"), "{msg}");
}

#[test]
fn qmat_refuses_an_undecodable_dtype_naming_the_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let q41 = GgufTensor {
        name: "blk.0.ffn_gate.weight".into(),
        shape: vec![32],
        dtype: GgmlType::Q4_1,
        data: vec![0u8; 20],
    };
    let reader = open_set(&dir, &[q41], &[]).expect("open");
    let quant = read_quant(&reader, "blk.0.ffn_gate.weight").expect("read_quant");
    let err = quant.qmat().expect_err("Q4_1 is not decodable by QMat");
    assert!(err.to_string().contains("blk.0.ffn_gate.weight"), "{err}");
}

#[test]
fn wrong_byte_length_is_refused_at_open_naming_the_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Eight F32 elements need 32 bytes; the payload is empty, so the shard ends before it.
    let short = GgufTensor {
        name: "blk.0.ssm_a".into(),
        shape: vec![8],
        dtype: GgmlType::F32,
        data: Vec::new(),
    };
    let err = open_set(&dir, &[f32_tensor("blk.0.ssm_norm.weight", &[1.0, 2.0])], &[short])
        .expect_err("truncated payload");
    let msg = err.to_string();
    assert!(msg.contains("blk.0.ssm_a") && msg.contains("truncated"), "{msg}");
}
