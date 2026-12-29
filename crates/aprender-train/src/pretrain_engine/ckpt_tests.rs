use tempfile::TempDir;

use super::super::config::SCHEMA_VERSION;
use super::*;

fn make_manifest(step: u64, payload: &[u8]) -> CheckpointManifest {
    CheckpointManifest {
        schema: SCHEMA_VERSION.into(),
        run_id: "ckpt-test".into(),
        step,
        tokens_seen: step * 1024,
        cursor: PretrainCursor::initial(7),
        weights_digest: *blake3::hash(payload).as_bytes(),
        optim_digest: [1; 32],
        config_digest: [2; 32],
    }
}

#[test]
fn pv_pretrain_007_torn_temp_and_corrupt_write_preserve_latest_verified() {
    let dir = TempDir::new().unwrap();
    let store = AtomicCheckpointStore::new(dir.path()).unwrap();

    let payload_10 = b"verified-weights-step-10";
    let m10 = make_manifest(10, payload_10);
    store.save_atomic(&m10, |p| Ok(std::fs::write(p, payload_10)?)).unwrap();
    assert_eq!(store.latest_verified().unwrap(), Some(m10.clone()));

    // Simulate an orphaned torn temp directory from a crash.
    let torn = dir.path().join(".tmp_step_00000020_9999");
    std::fs::create_dir_all(&torn).unwrap();
    std::fs::write(torn.join("weights.apr"), b"partial-write").unwrap();
    assert_eq!(store.latest_verified().unwrap(), Some(m10.clone()));

    // Simulate a corrupt payload write whose BLAKE3 does not match manifest.
    let m20 = make_manifest(20, b"expected-weights-step-20");
    let err = store.save_atomic(&m20, |p| Ok(std::fs::write(p, b"corrupted")?));
    assert!(matches!(err, Err(PretrainError::DigestMismatch { .. })));
    assert_eq!(store.latest_verified().unwrap(), Some(m10));
}

#[test]
fn pv_pretrain_007_corrupted_committed_step_fails_closed() {
    let dir = TempDir::new().unwrap();
    let store = AtomicCheckpointStore::new(dir.path()).unwrap();

    let payload_10 = b"verified-weights-step-10";
    let m10 = make_manifest(10, payload_10);
    store.save_atomic(&m10, |p| Ok(std::fs::write(p, payload_10)?)).unwrap();

    let payload_20 = b"verified-weights-step-20";
    let m20 = make_manifest(20, payload_20);
    store.save_atomic(&m20, |p| Ok(std::fs::write(p, payload_20)?)).unwrap();

    // Corrupt committed step_00000020 weights -> Jidoka must fail closed, not fall back to step 10.
    std::fs::write(store.step_dir(20).join("weights.apr"), b"bit-rot").unwrap();
    assert!(matches!(store.latest_verified(), Err(PretrainError::DigestMismatch { .. })));
}
