//! Falsification tests for CRUX Magnitude U-4 (#8150) alias lockfile resolver.

use pacha::alias_lock::{AliasLockError, AliasLockFile, PinnedAlias};
use std::collections::BTreeSet;

#[test]
fn u4_negative_control_missing_commit_fails_before_download_and_names_alias() {
    let mut lock = AliasLockFile::new();
    lock.entries.insert(
        "qwen3-0.6b".to_string(),
        PinnedAlias {
            repo: "Qwen/Qwen3-0.6B-GGUF".to_string(),
            commit: "deadbeef1234567890abcdef1234567890abcdef".to_string(),
            sha256: None,
        },
    );
    let known: BTreeSet<String> =
        ["1111111111111111111111111111111111111111".to_string()].into_iter().collect();

    let err = lock
        .resolve("qwen3-0.6b", None, Some(&known))
        .expect_err("non-existent pinned commit must be refused");
    assert_eq!(
        err,
        AliasLockError::MissingCommit {
            alias: "qwen3-0.6b".to_string(),
            repo: "Qwen/Qwen3-0.6B-GGUF".to_string(),
            commit: "deadbeef1234567890abcdef1234567890abcdef".to_string(),
        }
    );
    assert!(err.to_string().contains("qwen3-0.6b"));
}

#[test]
fn u4_pinned_alias_is_deterministic_and_revision_override_replaces_it() {
    let mut lock = AliasLockFile::new();
    let pin = "abcdef0123456789abcdef0123456789abcdef01".to_string();
    lock.entries.insert(
        "qwen35-2b".to_string(),
        PinnedAlias {
            repo: "Qwen/Qwen3.5-2B-GGUF".to_string(),
            commit: pin.clone(),
            sha256: Some("0".repeat(64)),
        },
    );
    let known: BTreeSet<String> = [pin.clone(), "main".to_string()].into_iter().collect();

    let first = lock.resolve("qwen35-2b", None, Some(&known)).expect("pinned resolve");
    let second = lock.resolve("qwen35-2b", None, Some(&known)).expect("second pinned resolve");
    assert_eq!(first, second);
    assert_eq!(first.commit, pin);
    assert!(!first.overridden);

    let overridden =
        lock.resolve("qwen35-2b", Some("main"), Some(&known)).expect("override resolve");
    assert_eq!(overridden.commit, "main");
    assert!(overridden.overridden);
}
