//! #8449: a hostile GGUF header must be refused by name, never allocated from first.
//!
//! Every length in the header is untrusted. These tests feed `from_bytes` lengths that
//! exceed the bytes actually present and assert an `Err` (no panic, no abort), and that
//! a length past the end keeps the short-read text the split reader's probe growth keys on.

use crate::gguf::GGUFModel;

const GGUF_MAGIC_LE: u32 = 0x4655_4747;
const TYPE_UINT32: u32 = 4;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;

/// GGUF v3 header with the given tensor and metadata counts, followed by `body`.
fn header(metadata_count: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC_LE.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&metadata_count.to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// A GGUF string: u64 length, then the bytes.
fn gguf_string(s: &str) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(s.as_bytes());
    out
}

fn kv(key: &str, value_type: u32, value: &[u8]) -> Vec<u8> {
    let mut out = gguf_string(key);
    out.extend_from_slice(&value_type.to_le_bytes());
    out.extend_from_slice(value);
    out
}

#[test]
fn test_8449_string_length_u64_max_is_refused_not_allocated() {
    // Key length u64::MAX with no bytes behind it.
    let bytes = header(1, &u64::MAX.to_le_bytes());
    let err = GGUFModel::from_bytes(&bytes).expect_err("u64::MAX string length must be refused");
    assert!(
        err.to_string().contains("failed to fill whole buffer"),
        "{err}"
    );
}

#[test]
fn test_8449_string_length_2_pow_40_is_refused_not_allocated() {
    // 1 TiB key length with a few bytes behind it.
    let mut body = (1u64 << 40).to_le_bytes().to_vec();
    body.extend_from_slice(b"abc");
    let bytes = header(1, &body);
    let err = GGUFModel::from_bytes(&bytes).expect_err("2^40 string length must be refused");
    assert!(
        err.to_string().contains("failed to fill whole buffer"),
        "{err}"
    );
}

#[test]
fn test_8449_valid_string_at_exact_remaining_bytes_still_parses() {
    // Boundary: a string value whose length equals the bytes left at the end of the file.
    let body = kv("k", TYPE_STRING, &gguf_string("v"));
    let bytes = header(1, &body);
    let model = GGUFModel::from_bytes(&bytes).expect("string ending exactly at EOF must parse");
    assert_eq!(model.metadata.len(), 1);
}

#[test]
fn test_8449_qwen35moe_block_count_2_pow_50_is_refused() {
    use crate::gguf::qwen35moe_load::parse_qwen35moe_meta;

    let mut body = kv(
        "general.architecture",
        TYPE_STRING,
        &gguf_string("qwen35moe"),
    );
    body.extend(kv(
        "qwen35moe.block_count",
        TYPE_UINT64,
        &(1u64 << 50).to_le_bytes(),
    ));
    body.extend(kv(
        "qwen35moe.full_attention_interval",
        TYPE_UINT32,
        &4u32.to_le_bytes(),
    ));
    body.extend(kv(
        "qwen35moe.expert_count",
        TYPE_UINT32,
        &8u32.to_le_bytes(),
    ));
    body.extend(kv(
        "qwen35moe.expert_used_count",
        TYPE_UINT32,
        &2u32.to_le_bytes(),
    ));
    let model = GGUFModel::from_bytes(&header(5, &body)).expect("header parses");
    let err = parse_qwen35moe_meta(&model).expect_err("block_count 2^50 must be refused");
    assert!(err.to_string().contains("block_count"), "{err}");
}

#[test]
fn test_8449_array_nesting_past_depth_limit_is_refused() {
    // 64 nested single-element arrays; each level is (elem type u32 = 9, len u64 = 1).
    let depth = 64;
    let mut body = gguf_string("nested");
    body.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
    for _ in 0..depth {
        body.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        body.extend_from_slice(&1u64.to_le_bytes());
    }
    body.extend_from_slice(&TYPE_UINT32.to_le_bytes());
    body.extend_from_slice(&0u64.to_le_bytes());
    let err =
        GGUFModel::from_bytes(&header(1, &body)).expect_err("64-deep nesting must be refused");
    assert!(err.to_string().contains("nesting"), "{err}");
}

#[test]
fn test_8449_duplicate_metadata_key_is_refused() {
    let mut body = kv("general.alignment", TYPE_UINT32, &32u32.to_le_bytes());
    body.extend(kv("general.alignment", TYPE_UINT32, &64u32.to_le_bytes()));
    let err = GGUFModel::from_bytes(&header(2, &body)).expect_err("duplicate key must be refused");
    assert!(err.to_string().contains("duplicate"), "{err}");
}
