use super::*;

#[test]
fn u4_negative_control_missing_commit_fails_before_download_and_names_alias() {
    let mut lock = AliasLockFile::new();
    lock.entries.insert(
        "qwen3-0.6b".to_string(),
        PinnedAlias {
            repo: "Qwen/Qwen3-0.6B-GGUF".to_string(),
            commit: "deadbeef1234567890abcdef1234567890abcdef".to_string(),
            sha256: None,
            file_digests: BTreeMap::new(),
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
            file_digests: BTreeMap::new(),
        },
    );
    let known: BTreeSet<String> = [pin.clone(), "main".to_string()].into_iter().collect();

    let first = lock.resolve("qwen35-2b", None, Some(&known)).expect("pinned resolve");
    let second = lock.resolve("qwen35-2b", None, Some(&known)).expect("second pinned resolve");
    assert_eq!(first, second);
    assert_eq!(first.commit, pin);
    assert!(!first.overridden);
    assert_eq!(first.verification, VerificationStatus::Verified);
    assert!(first.receipt_eligible);

    let err = lock
        .resolve("qwen35-2b", Some("main"), Some(&known))
        .expect_err("branch override refused without opt-in");
    assert!(
        matches!(err, AliasLockError::BranchRevisionNotAllowed { ref revision, .. } if revision == "main")
    );

    let overridden = lock
        .resolve_with_policy("qwen35-2b", Some("main"), Some(&known), true)
        .expect("override resolve");
    assert_eq!(overridden.commit, "main");
    assert!(overridden.overridden);
    assert!(!overridden.receipt_eligible);
}

fn sample_lock(file_digests: BTreeMap<String, String>) -> AliasLockFile {
    let mut lock = AliasLockFile::new();
    lock.entries.insert(
        "qwen35-2b".to_string(),
        PinnedAlias {
            repo: "Qwen/Qwen3.5-2B-GGUF".to_string(),
            commit: "abcdef0123456789abcdef0123456789abcdef01".to_string(),
            sha256: None,
            file_digests,
        },
    );
    lock
}

#[test]
fn d10_resolve_without_known_commits_is_unverified() {
    let lock = sample_lock(BTreeMap::new());
    let resolved = lock.resolve("qwen35-2b", None, None).expect("unverified resolve");
    assert_eq!(resolved.verification, VerificationStatus::Unverified);
    assert!(resolved.receipt_eligible);
}

#[test]
fn d10_verify_file_digests_passes_matching_and_refuses_missing_or_mismatched() {
    let digests = BTreeMap::from([
        ("model-00001-of-00002.safetensors".to_string(), "a".repeat(64)),
        ("tokenizer.json".to_string(), "b".repeat(64)),
    ]);
    let lock = sample_lock(digests.clone());
    assert_eq!(lock.verify_file_digests("qwen35-2b", &digests), Ok(()));

    let mut mismatched = digests.clone();
    mismatched.insert("tokenizer.json".to_string(), "c".repeat(64));
    let err = lock.verify_file_digests("qwen35-2b", &mismatched).expect_err("mismatch");
    assert!(
        matches!(err, AliasLockError::FileDigestMismatch { ref file, .. } if file == "tokenizer.json")
    );

    let mut missing = digests.clone();
    missing.remove("model-00001-of-00002.safetensors");
    let err = lock.verify_file_digests("qwen35-2b", &missing).expect_err("missing");
    assert!(
        matches!(err, AliasLockError::MissingFileDigest { ref file, .. } if file == "model-00001-of-00002.safetensors")
    );

    let mut extra = digests;
    extra.insert("pytorch_model.bin".to_string(), "d".repeat(64));
    let err = lock.verify_file_digests("qwen35-2b", &extra).expect_err("extra file");
    assert!(
        matches!(err, AliasLockError::UnexpectedFileDigest { ref file, .. } if file == "pytorch_model.bin")
    );

    let hex_branch = lock
        .resolve_with_policy("qwen35-2b", Some("cafebabe"), None, false)
        .expect_err("short hex is branch");
    assert!(
        matches!(hex_branch, AliasLockError::BranchRevisionNotAllowed { ref revision, .. } if revision == "cafebabe")
    );
}

#[test]
fn d10_invalid_pinned_commit_refuses_with_invalid_commit() {
    let upper = "A".repeat(40);
    for bad in ["not-a-sha", "cafebabe", upper.as_str()] {
        let mut lock = AliasLockFile::new();
        lock.entries.insert(
            "bad-alias".to_string(),
            PinnedAlias {
                repo: "Qwen/Qwen3.5-2B-GGUF".to_string(),
                commit: bad.to_string(),
                sha256: None,
                file_digests: BTreeMap::new(),
            },
        );
        let err = lock.resolve("bad-alias", None, None).expect_err("invalid commit refused");
        assert_eq!(
            err,
            AliasLockError::InvalidCommit {
                alias: "bad-alias".to_string(),
                commit: bad.to_string(),
            }
        );
        assert!(err.to_string().contains("bad-alias"));
    }
}
