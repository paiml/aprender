//! Falsifiers for `contracts/gguf-tensor-range-v1.yaml`: sizes and offsets come from the file, so
//! no arithmetic on them may wrap.

use crate::gguf::{
    GGUFHeader, GGUFModel, TensorInfo, GGUF_MAGIC, GGUF_TYPE_F32, GGUF_TYPE_Q4_0, GGUF_VERSION_V3,
};
use std::collections::HashMap;

/// FALSIFY-GTR-001: `2^62` values of 4 bytes are `2^64` bytes. A release build wrapped that to zero
/// bytes and returned an empty tensor; a debug build panicked.
#[test]
fn falsify_gtr_001_size_that_wraps_is_an_error() {
    let file = [0u8; 64];
    for (qtype, size) in [
        (GGUF_TYPE_F32, 1usize << 62),
        (GGUF_TYPE_F32, (1 << 62) + 1),
        (GGUF_TYPE_F32, usize::MAX),
        (GGUF_TYPE_Q4_0, usize::MAX),
    ] {
        let result = GGUFModel::dequantize_at(qtype, &file, 0, size);
        assert!(result.is_err(), "type {qtype}, {size} values: {result:?}");
    }
}

/// FALSIFY-GTR-002: a range that fits is read, up to the last byte, and one value more is an error.
#[test]
fn falsify_gtr_002_range_ends_with_the_file() {
    let mut file = vec![0u8; 4];
    file.extend([1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()));
    let read = |offset, size| GGUFModel::dequantize_at(GGUF_TYPE_F32, &file, offset, size);
    assert_eq!(read(4, 2).expect("fits"), [1.5, -2.0]);
    assert_eq!(read(12, 0).expect("empty"), [0.0; 0]);
    assert!(read(4, 3).is_err());
    assert!(read(5, 2).is_err());
    assert!(read(13, 0).is_err());
    assert!(read(usize::MAX, 1).is_err());
}

/// FALSIFY-GTR-003: the start of the data section plus the offset of a tensor may not wrap to a place
/// inside the file.
#[test]
fn falsify_gtr_003_offset_that_wraps_is_an_error() {
    let model = |offset| GGUFModel {
        header: GGUFHeader {
            magic: GGUF_MAGIC,
            version: GGUF_VERSION_V3,
            tensor_count: 1,
            metadata_count: 0,
        },
        metadata: HashMap::new(),
        tensors: vec![TensorInfo {
            name: "t".to_string(),
            n_dims: 1,
            dims: vec![1],
            qtype: GGUF_TYPE_F32,
            offset,
        }],
        tensor_data_start: 32,
    };
    let file = [0u8; 64];
    assert_eq!(model(4).get_tensor_f32("t", &file).expect("fits"), [0.0]);
    for offset in [u64::MAX, u64::MAX - 31, 32] {
        let result = model(offset).get_tensor_f32("t", &file);
        assert!(result.is_err(), "offset {offset}: {result:?}");
    }
}
