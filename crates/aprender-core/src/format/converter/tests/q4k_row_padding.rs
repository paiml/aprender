//! A K-quant matrix whose width is not a multiple of 256 is stored row by row, each row
//! padded to whole super-blocks. Writer and readers must agree on that.

use super::super::*;
use crate::format::v2::{AprV2Reader, AprV2ReaderRef};
use crate::format::AprV2DequantExt;

const ROWS: usize = 5;
const COLS: usize = 300;
const NAME: &str = "model.layers.0.mlp.up_proj.weight";

/// Each row has its own size, so a value taken from another row is far off.
fn matrix() -> Vec<f32> {
    (0..ROWS * COLS)
        .map(|i| row_size(i) * ((i % COLS % 13) as f32 - 6.0))
        .collect()
}

/// Rows of 1, 4, 16, 64 and 256.
fn row_size(i: usize) -> f32 {
    4.0f32.powi((i / COLS) as i32)
}

/// Every row decoded on its own: the reference.
fn decode_row_by_row(data: &[f32], codec: fn(&[f32]) -> Vec<f32>) -> Vec<f32> {
    data.chunks(COLS)
        .flat_map(|row| codec(row)[..COLS].to_vec())
        .collect()
}

fn q4k(row: &[f32]) -> Vec<f32> {
    dequantize_q4_k_to_f32(&trueno_quant::quantize_q4_k(row), row.len())
}

fn q6k(row: &[f32]) -> Vec<f32> {
    trueno_quant::dequantize_q6_k_to_f32(&trueno_quant::quantize_q6_k(row), row.len())
}

fn assert_close(decoded: &[f32], original: &[f32]) {
    for (i, (a, b)) in decoded.iter().zip(original).enumerate() {
        assert!(
            (a - b).abs() < 0.6 * row_size(i),
            "element {i}: {a} for {b}"
        );
    }
}

/// FALSIFY-QS-008: written, read back by every reader, each value is in its own row.
#[test]
fn falsify_qs_008_padded_rows_survive_the_file() {
    let data = matrix();
    let expected = decode_row_by_row(&data, q4k);
    assert_close(&expected, &data);

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("m.apr");
    let tensors = BTreeMap::from([(NAME.to_string(), (data, vec![ROWS, COLS]))]);
    let q4 = Some(QuantizationType::Q4K);
    save_model_tensors_with_config(&tensors, &path, None, q4, None).expect("save");
    let file = std::fs::read(&path).expect("read");

    let reader = AprV2Reader::from_bytes(&file).expect("parse");
    let stored = reader.get_tensor_data(NAME).expect("bytes");
    assert_eq!(stored.len(), ROWS * COLS.div_ceil(256) * 144);
    assert_eq!(reader.get_tensor_as_f32(NAME).expect("decode"), expected);

    let by_ref = AprV2ReaderRef::from_bytes(&file).expect("parse");
    assert_eq!(by_ref.get_tensor_as_f32(NAME).expect("decode"), expected);

    let other = crate::serialization::apr::AprReader::from_bytes(file).expect("parse");
    assert_eq!(other.read_tensor_as_f32(NAME).expect("decode"), expected);
}

/// The same for `Q6_K`, which has a block size of its own.
#[test]
fn q6k_padded_rows_survive_the_file() {
    let data = matrix();
    let bytes = trueno_quant::quantize_q6_k_matrix(&data, &[ROWS, COLS]);
    let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
    writer.add_q6k_raw_tensor(NAME, vec![ROWS, COLS], bytes);
    let file = writer.write().expect("write");
    let reader = AprV2Reader::from_bytes(&file).expect("parse");
    let decoded = reader.get_tensor_as_f32(NAME).expect("decode");
    assert_eq!(decoded, decode_row_by_row(&data, q6k));
    assert_close(&decoded, &data);
}

/// Files whose matrix was written as one run have fewer bytes and stay readable.
#[test]
fn a_matrix_stored_as_one_run_is_read_as_one() {
    let data = matrix();
    let bytes = trueno_quant::quantize_q4_k(&data);
    assert!(bytes.len() < ROWS * COLS.div_ceil(256) * 144);
    let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
    writer.add_q4k_raw_tensor(NAME, vec![ROWS, COLS], bytes);
    let file = writer.write().expect("write");
    let reader = AprV2Reader::from_bytes(&file).expect("parse");
    assert_eq!(
        reader.get_tensor_as_f32(NAME).expect("decode"),
        q4k(&data),
        "one run of blocks"
    );
}

/// The quantize-and-decode step of an export shows the error of the padded layout.
#[test]
fn export_round_trip_quantizes_row_by_row() {
    let data = matrix();
    let expected = decode_row_by_row(&data, q4k);
    let tensors = BTreeMap::from([(NAME.to_string(), (data, vec![ROWS, COLS]))]);
    let native = NativeF32Tensors::new(tensors);
    let result = quantize_tensors(&native, &QuantizationType::Q4K).expect("quantize");
    assert_eq!(result.as_ref()[NAME].0, expected);
}
