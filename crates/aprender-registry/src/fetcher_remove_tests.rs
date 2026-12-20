use super::*;

#[test]
fn rollback_after_unlink_err_propagates_manifest_rollback_failure() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    std::fs::create_dir_all(&cache).expect("mkdir");
    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open");

    let target = cache.join("stuck.gguf");
    let entry = CacheEntry::new("org/rb", "stuck.gguf", 10, String::new(), target.clone());

    // Block manifest.json.tmp so rollback save_manifest_checked() fails!
    let blocker = cache.join("manifest.json.tmp");
    std::fs::create_dir(&blocker).expect("block tmp");

    let err = fetcher.rollback_after_unlink_err(
        vec![entry],
        &target,
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unlink denied"),
    );
    let msg = err.to_string();
    assert!(
        msg.contains("unlink denied") && msg.contains("manifest rollback also failed"),
        "returned error must report BOTH unlink and rollback failures: {msg}"
    );
    assert_eq!(fetcher.list().len(), 1, "in-memory entry must still be restored");
    std::fs::remove_dir(&blocker).expect("unblock");
}
