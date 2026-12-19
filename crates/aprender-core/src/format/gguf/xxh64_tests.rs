use super::*;
use crate::format::rosetta::RosettaStone;
use std::fs::File;
use std::io::Write;

#[test]
fn xxh64_matches_reference_vectors() {
    assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
    assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
    assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
    // Multi-stripe (> 32B) determinism & non-zero seed check
    let payload: Vec<u8> = (0..1024u32).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    assert_eq!(xxh64(&payload, 0), xxh64(&payload, 0));
    assert_ne!(xxh64(&payload, 0), xxh64(&payload, 1));
}

fn write_two_tensor_gguf(path: &Path, t0: &[u8], t1: &[u8], truncate_bytes: usize) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    let specs: [(&[u8], u64, u64); 2] = [
        (b"blk.0.w", (t0.len() / 4) as u64, 0),
        (b"blk.1.w", (t1.len() / 4) as u64, t0.len() as u64),
    ];
    for (name, elems, off) in specs {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&elems.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let aligned = (hdr.len() + 31) & !31;
    hdr.resize(aligned, 0);
    let mut full = hdr;
    full.extend_from_slice(t0);
    full.extend_from_slice(t1);
    full.truncate(full.len().saturating_sub(truncate_bytes));
    let mut f = File::create(path).expect("create gguf");
    f.write_all(&full).expect("write gguf");
}

#[test]
fn hash_gguf_tensors_xxh64_parallel_matches_oneshot_and_refuses_truncation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ok_path = dir.path().join("two.gguf");
    let t0: Vec<u8> = (0..128u8).collect();
    let t1: Vec<u8> = (0..256u32).map(|i| (i ^ 0xA5) as u8).collect();
    write_two_tensor_gguf(&ok_path, &t0, &t1, 0);

    let hashes = hash_gguf_tensors_xxh64(&ok_path).expect("hash valid gguf");
    assert_eq!(hashes.len(), 2);
    assert_eq!(hashes[0].name, "blk.0.w");
    assert_eq!(hashes[0].size_bytes, t0.len() as u64);
    assert_eq!(hashes[0].xxh64, xxh64(&t0, 0));
    assert_eq!(hashes[1].name, "blk.1.w");
    assert_eq!(hashes[1].size_bytes, t1.len() as u64);
    assert_eq!(hashes[1].xxh64, xxh64(&t1, 0));

    let rep = RosettaStone::new()
        .validate_metadata_only(&ok_path)
        .expect("metadata-only validate");
    assert!(rep.is_valid);
    assert_eq!(rep.tensor_count, 2);

    let trunc_path = dir.path().join("trunc.gguf");
    write_two_tensor_gguf(&trunc_path, &t0, &t1, 4);
    assert!(hash_gguf_tensors_xxh64(&trunc_path).is_err());
    assert!(RosettaStone::new()
        .validate_metadata_only(&trunc_path)
        .is_err());
}
