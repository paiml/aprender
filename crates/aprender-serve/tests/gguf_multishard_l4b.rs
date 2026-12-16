//! Falsification tests for #8079 / G-4 multi-shard GGUF sibling discovery & tensor resolution.

use realizar::gguf::shard_discovery::{
    discover_gguf_shards, parse_gguf_shard_name, ShardDiscoveryError, ShardedTensorIndex,
};
use std::fs;
use std::path::Path;

#[test]
fn g4_discovers_both_qwen4_shards_and_resolves_shard2_ple_tensor() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let s1 = tmp
        .path()
        .join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
    let s2 = tmp
        .path()
        .join("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf");
    fs::write(&s1, b"GGUF").expect("write shard 1");
    fs::write(&s2, b"GGUF").expect("write shard 2");

    let spec = parse_gguf_shard_name(&s1).expect("sharded name must parse");
    assert_eq!(spec.index, 1);
    assert_eq!(spec.total, 2);

    let shards = discover_gguf_shards(&s1).expect("both shards present");
    assert_eq!(shards, vec![s1, s2]);

    let idx = ShardedTensorIndex::from_shard_lists(&[
        vec!["token_embd.weight".to_string()],
        vec!["per_layer_token_embd.weight".to_string()],
    ])
    .expect("disjoint shards");
    assert_eq!(idx.locate("token_embd.weight").unwrap(), 0);
    assert_eq!(idx.locate("per_layer_token_embd.weight").unwrap(), 1);
}

#[test]
fn g4_negative_control_missing_shard2_fails_closed_naming_exact_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let s1 = tmp
        .path()
        .join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
    fs::write(&s1, b"GGUF").expect("write shard 1 only");

    let err = discover_gguf_shards(&s1).expect_err("missing shard 2 must fail closed");
    assert!(matches!(
        err,
        ShardDiscoveryError::MissingShard {
            shard_index: 2,
            total_shards: 2,
            ..
        }
    ));
    assert!(err.to_string().contains("00002-of-00002.gguf"));

    // Single-file GGUF returns itself cleanly.
    let single = Path::new("/models/tiny.gguf");
    assert!(parse_gguf_shard_name(single).is_none());
    assert_eq!(
        discover_gguf_shards(single).unwrap(),
        vec![single.to_path_buf()]
    );
}
