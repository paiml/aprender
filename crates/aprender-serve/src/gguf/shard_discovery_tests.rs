//! #8079 unit tests for multi-shard GGUF sibling discovery, `split.count` validation,
//! and cross-shard tensor offset indexing (`ShardedGgufSet`).

use super::*;
use std::path::Path;

fn write_minimal_gguf(path: &Path, split_count: Option<u16>, tensors: &[(&str, u64)]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(u64::from(split_count.is_some())).to_le_bytes());

    if let Some(sc) = split_count {
        let key = b"split.count";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&2u32.to_le_bytes()); // GGUF_TYPE_UINT16
        buf.extend_from_slice(&sc.to_le_bytes());
    }

    let mut offset: u64 = 0;
    let mut payload_len: usize = 0;
    for &(name, elems) in tensors {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
        buf.extend_from_slice(&elems.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&offset.to_le_bytes());
        let byte_size = (elems as usize) * 4;
        let aligned = (byte_size + 31) & !31;
        offset += aligned as u64;
        payload_len += aligned;
    }

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + payload_len, 0u8);
    std::fs::write(path, &buf).expect("write synthetic gguf");
}

#[test]
fn single_file_gguf_resolves_to_self_and_locates_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let single = dir.path().join("qwen4.gguf");
    write_minimal_gguf(&single, None, &[("token_embd.weight", 8)]);

    let set = ShardedGgufSet::open(&single).expect("single-file gguf opens");
    assert_eq!(set.shards, vec![single.clone()]);
    let loc = set
        .locate_tensor("token_embd.weight")
        .expect("tensor located");
    assert_eq!(loc.shard_index, 0);
    assert_eq!(loc.shard_path, single);
    assert!(loc.file_offset > 0);
}

#[test]
fn two_shard_gguf_discovers_both_and_locates_shard2_tensor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("model-00001-of-00002.gguf");
    let shard2 = dir.path().join("model-00002-of-00002.gguf");
    write_minimal_gguf(&shard1, Some(2), &[("blk.0.attn_q.weight", 8)]);
    write_minimal_gguf(&shard2, Some(2), &[("per_layer_token_embd.weight", 16)]);

    let set = ShardedGgufSet::open(&shard1).expect("2-shard gguf opens from shard 1");
    assert_eq!(set.shards, vec![shard1.clone(), shard2.clone()]);

    let s1 = set
        .locate_tensor("blk.0.attn_q.weight")
        .expect("shard 1 tensor found");
    assert_eq!(s1.shard_index, 0);
    assert_eq!(s1.shard_path, shard1);

    let s2 = set
        .locate_tensor("per_layer_token_embd.weight")
        .expect("shard 2 tensor found across shards");
    assert_eq!(s2.shard_index, 1);
    assert_eq!(s2.shard_path, shard2);
    assert!(s2.file_offset > 0);
}

#[test]
fn missing_shard_2_fails_closed_naming_missing_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("model-00001-of-00002.gguf");
    write_minimal_gguf(&shard1, Some(2), &[("blk.0.attn_q.weight", 8)]);

    let err = ShardedGgufSet::open(&shard1).expect_err("missing shard 2 must fail closed");
    assert!(
        matches!(
            &err,
            ShardDiscoveryError::MissingShard {
                expected_path,
                shard_index: 2,
                total_shards: 2,
            } if expected_path.ends_with("model-00002-of-00002.gguf")
        ),
        "unexpected error: {err:?}"
    );
    assert!(err.to_string().contains("model-00002-of-00002.gguf"));
}

#[test]
fn mismatched_split_count_metadata_fails_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("model-00001-of-00002.gguf");
    let shard2 = dir.path().join("model-00002-of-00002.gguf");
    write_minimal_gguf(&shard1, Some(3), &[("a.weight", 4)]);
    write_minimal_gguf(&shard2, Some(2), &[("b.weight", 4)]);

    let err = ShardedGgufSet::open(&shard1).expect_err("split.count=3 on 2-shard set must fail");
    assert!(
        matches!(
            err,
            ShardDiscoveryError::SplitCountMismatch {
                metadata_split_count: 3,
                discovered_shards: 2,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    let non_sharded = dir.path().join("single.gguf");
    write_minimal_gguf(&non_sharded, Some(2), &[("a.weight", 4)]);
    let err2 = ShardedGgufSet::open(&non_sharded)
        .expect_err("split.count=2 on non-sharded filename must fail");
    assert!(matches!(
        err2,
        ShardDiscoveryError::SplitCountMismatch {
            metadata_split_count: 2,
            discovered_shards: 1,
            ..
        }
    ));
}

#[test]
fn opening_from_shard_2_resolves_full_ordered_shard_set() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("model-00001-of-00002.gguf");
    let shard2 = dir.path().join("model-00002-of-00002.gguf");
    write_minimal_gguf(&shard1, Some(2), &[("token_embd.weight", 8)]);
    write_minimal_gguf(&shard2, Some(2), &[("per_layer_token_embd.weight", 16)]);

    let set = ShardedGgufSet::open(&shard2).expect("opening from shard 2 resolves full set");
    assert_eq!(set.shards, vec![shard1.clone(), shard2.clone()]);
    assert_eq!(
        set.locate_tensor("token_embd.weight")
            .expect("shard 1 tensor")
            .shard_index,
        0
    );
    assert_eq!(
        set.locate_tensor("per_layer_token_embd.weight")
            .expect("shard 2 tensor")
            .shard_index,
        1
    );
}

#[test]
fn duplicate_case_variant_shard_index_fails_closed_naming_both_paths() {
    let dir = tempfile::tempdir().expect("tempdir");
    let upper = dir.path().join("Qwen-00001-of-00002.gguf");
    let lower = dir.path().join("qwen-00001-of-00002.gguf");
    let shard2 = dir.path().join("Qwen-00002-of-00002.gguf");
    write_minimal_gguf(&upper, Some(2), &[("a.weight", 4)]);
    write_minimal_gguf(&lower, Some(2), &[("b.weight", 4)]);
    write_minimal_gguf(&shard2, Some(2), &[("c.weight", 4)]);

    let err =
        discover_gguf_shards(&upper).expect_err("colliding shard 1 filenames must fail closed");
    assert!(
        matches!(
            err,
            ShardDiscoveryError::DuplicateShard { shard_index: 1, .. }
        ),
        "unexpected error: {err:?}"
    );
    let msg = err.to_string();
    assert!(msg.contains("Qwen-00001-of-00002.gguf"), "{msg}");
    assert!(msg.contains("qwen-00001-of-00002.gguf"), "{msg}");
}

#[test]
fn overflowing_shard_number_fails_closed_instead_of_single_file_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    for name in [
        "m-00001-of-99999999999999999999.gguf",
        "m-99999999999999999999-of-00002.gguf",
    ] {
        let p = dir.path().join(name);
        let err = discover_gguf_shards(&p).expect_err(
            "overflowing shard numbering must fail closed, not fall through to single-file",
        );
        assert!(
            matches!(err, ShardDiscoveryError::InvalidShardNumbering { .. }),
            "{name}: unexpected error: {err:?}"
        );
    }
}
