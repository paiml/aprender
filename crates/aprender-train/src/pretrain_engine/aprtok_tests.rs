use tempfile::TempDir;

use super::super::aprtok::{AprtokHeader, AprtokShard, TokenDtype, APRTOK_HEADER_BYTES};
use super::*;

#[test]
fn aprtok_roundtrip_u16_and_u32_with_doc_ids() {
    let dir = TempDir::new().unwrap();
    let vh = *blake3::hash(b"vocab-v1").as_bytes();
    let tokens = [10u32, 20, 30, 40, 50, 60];
    let docs = [0u64, 3, 5];

    for (name, dtype) in [("u16.aprtok", TokenDtype::U16), ("u32.aprtok", TokenDtype::U32)] {
        let path = dir.path().join(name);
        let digest = write_aprtok(&path, dtype, vh, &tokens, &docs).unwrap();
        let shard = AprtokShard::open(&path).unwrap();
        assert_eq!(shard.header().blake3_digest, digest);
        assert_eq!(shard.vocab_hash(), vh);
        assert_eq!(shard.token_count(), tokens.len());
        for (i, &expected) in tokens.iter().enumerate() {
            assert_eq!(shard.token_at(i).unwrap(), expected);
        }
        assert_eq!(shard.doc_id_at(0), 0);
        assert_eq!(shard.doc_id_at(2), 0);
        assert_eq!(shard.doc_id_at(3), 1);
        assert_eq!(shard.doc_id_at(5), 2);
    }
}

#[test]
fn aprtok_refuses_corrupt_truncated_or_unsorted_files() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shard.aprtok");
    let vh = *blake3::hash(b"vocab").as_bytes();
    write_aprtok(&path, TokenDtype::U16, vh, &[1, 2, 3, 4], &[0, 2]).unwrap();

    // Flip a payload byte -> DigestMismatch
    let mut bytes = std::fs::read(&path).unwrap();
    let corrupt_path = dir.path().join("corrupt.aprtok");
    bytes[APRTOK_HEADER_BYTES + 33] ^= 0xFF;
    std::fs::write(&corrupt_path, &bytes).unwrap();
    assert!(matches!(AprtokShard::open(&corrupt_path), Err(PretrainError::DigestMismatch { .. })));

    // Truncated file -> InvalidConfig
    let trunc_path = dir.path().join("trunc.aprtok");
    std::fs::write(&trunc_path, &bytes[..32]).unwrap();
    assert!(matches!(AprtokShard::open(&trunc_path), Err(PretrainError::InvalidConfig(_))));

    // Unsorted doc_offsets with valid BLAKE3 -> refused by reader
    let mut unsorted = std::fs::read(&path).unwrap();
    let docs_start = unsorted.len() - 16;
    unsorted[docs_start..docs_start + 8].copy_from_slice(&2u64.to_le_bytes());
    unsorted[docs_start + 8..docs_start + 16].copy_from_slice(&1u64.to_le_bytes());
    let new_digest = *blake3::hash(&unsorted[APRTOK_HEADER_BYTES..]).as_bytes();
    let mut hdr = AprtokHeader::from_bytes(&unsorted).unwrap();
    hdr.blake3_digest = new_digest;
    unsorted[..APRTOK_HEADER_BYTES].copy_from_slice(&hdr.to_bytes());
    let unsorted_path = dir.path().join("unsorted.aprtok");
    std::fs::write(&unsorted_path, &unsorted).unwrap();
    assert!(matches!(AprtokShard::open(&unsorted_path), Err(PretrainError::InvalidConfig(_))));
}
