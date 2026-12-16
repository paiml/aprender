//! CRUX Magnitude U-4 (#8150): immutable alias lockfile resolver & verifier.
//!
//! Pins each alias in `configs/aliases.yaml` to an immutable repository commit
//! so repeated pulls fetch the exact same commit unless `--revision` is passed.
//! A lock entry naming a missing commit fails before download and names the alias.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Current lockfile schema version.
pub const ALIAS_LOCK_SCHEMA: u32 = 1;

/// One pinned alias entry recorded in the lockfile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedAlias {
    /// Upstream repository identifier (e.g. `Qwen/Qwen3-0.6B-GGUF`).
    pub repo: String,
    /// Immutable 40-char git/hub commit SHA.
    pub commit: String,
    /// Optional content digest for verification.
    pub sha256: Option<String>,
    /// Per-file expected SHA-256 digests (e.g. weight shards and tokenizer files).
    #[serde(default)]
    pub file_digests: BTreeMap<String, String>,
}

/// Immutable alias lockfile mapping alias names to pinned commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasLockFile {
    /// Lockfile schema version (must equal [`ALIAS_LOCK_SCHEMA`]).
    pub schema_version: u32,
    /// Map of alias name -> pinned commit metadata.
    pub entries: BTreeMap<String, PinnedAlias>,
}

/// Whether a resolved commit was verified against an upstream commit set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    /// Commit was checked against `known_commits` and confirmed present.
    Verified,
    /// No `known_commits` set was supplied; commit existence was not verified.
    Unverified,
}

/// Resolution result for a pull request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedAlias {
    /// Alias name that was resolved.
    pub alias: String,
    /// Upstream repository identifier.
    pub repo: String,
    /// Commit or revision selected for download.
    pub commit: String,
    /// Whether an explicit `--revision` override bypassed the lockfile pin.
    pub overridden: bool,
    /// Whether the target commit was verified against upstream `known_commits`.
    pub verification: VerificationStatus,
    /// Whether this resolution is eligible for reproducible receipt issuance.
    pub receipt_eligible: bool,
}

/// Refusal reasons when resolving or verifying an alias lockfile entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AliasLockError {
    /// Unsupported lockfile schema version.
    UnsupportedSchema(u32),
    /// Alias is not present in the lockfile.
    UnknownAlias(String),
    /// Lock entry commit is empty or malformed.
    InvalidCommit { alias: String, commit: String },
    /// Lock entry names a commit that does not exist upstream.
    MissingCommit { alias: String, repo: String, commit: String },
    /// Non-SHA branch/tag revision override was attempted without explicit opt-in.
    BranchRevisionNotAllowed { alias: String, revision: String },
    /// Expected per-file digest was absent from the observed file map.
    MissingFileDigest { alias: String, file: String },
    /// Observed per-file digest did not match the pinned lockfile digest.
    FileDigestMismatch { alias: String, file: String, expected: String, actual: String },
    /// Observed file is not present in the lockfile's pinned `file_digests`.
    UnexpectedFileDigest { alias: String, file: String },
}

impl fmt::Display for AliasLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchema(v) => write!(f, "unsupported alias lock schema version: {v}"),
            Self::UnknownAlias(a) => write!(f, "alias `{a}` not found in alias lockfile"),
            Self::InvalidCommit { alias, commit } => {
                write!(f, "alias `{alias}` has malformed commit `{commit}`")
            }
            Self::MissingCommit { alias, repo, commit } => {
                write!(f, "alias `{alias}` pins commit `{commit}` which does not exist in `{repo}`")
            }
            Self::BranchRevisionNotAllowed { alias, revision } => {
                write!(f, "alias `{alias}` branch revision `{revision}` is not allowed")
            }
            Self::MissingFileDigest { alias, file } => {
                write!(f, "alias `{alias}` missing observed digest for `{file}`")
            }
            Self::FileDigestMismatch { alias, file, expected, actual } => {
                write!(f, "alias `{alias}` digest mismatch for `{file}`: {expected} != {actual}")
            }
            Self::UnexpectedFileDigest { alias, file } => {
                write!(f, "alias `{alias}` observed unpinned file `{file}` not in lockfile")
            }
        }
    }
}

impl std::error::Error for AliasLockError {}

fn is_hex_commit(s: &str) -> bool {
    batuta_common::CommitSha::parse(s).is_ok()
}

impl AliasLockFile {
    /// Create a new empty lockfile at [`ALIAS_LOCK_SCHEMA`].
    #[must_use]
    pub fn new() -> Self {
        Self { schema_version: ALIAS_LOCK_SCHEMA, entries: BTreeMap::new() }
    }

    fn lookup(&self, alias: &str) -> Result<&PinnedAlias, AliasLockError> {
        if self.schema_version != ALIAS_LOCK_SCHEMA {
            return Err(AliasLockError::UnsupportedSchema(self.schema_version));
        }
        self.entries.get(alias).ok_or_else(|| AliasLockError::UnknownAlias(alias.to_string()))
    }

    /// Resolve `alias`, using its pinned commit unless `revision_override` is given.
    pub fn resolve(
        &self,
        alias: &str,
        revision_override: Option<&str>,
        known_commits: Option<&BTreeSet<String>>,
    ) -> Result<ResolvedAlias, AliasLockError> {
        self.resolve_with_policy(alias, revision_override, known_commits, false)
    }

    /// Resolve `alias` with explicit control over non-SHA branch overrides (`receipt_eligible = false`).
    pub fn resolve_with_policy(
        &self,
        alias: &str,
        revision_override: Option<&str>,
        known_commits: Option<&BTreeSet<String>>,
        allow_branch_revision: bool,
    ) -> Result<ResolvedAlias, AliasLockError> {
        let entry = self.lookup(alias)?;
        let (commit, overridden, receipt_eligible) =
            match revision_override.map(str::trim).filter(|s| !s.is_empty()) {
                Some(rev) if is_hex_commit(rev) => (rev.to_string(), true, true),
                Some(rev) if allow_branch_revision => (rev.to_string(), true, false),
                Some(rev) => {
                    return Err(AliasLockError::BranchRevisionNotAllowed {
                        alias: alias.to_string(),
                        revision: rev.to_string(),
                    });
                }
                None => {
                    if !is_hex_commit(&entry.commit) {
                        return Err(AliasLockError::InvalidCommit {
                            alias: alias.to_string(),
                            commit: entry.commit.clone(),
                        });
                    }
                    (entry.commit.clone(), false, true)
                }
            };

        let verification = match known_commits {
            Some(known) => {
                if !known.contains(&commit) {
                    return Err(AliasLockError::MissingCommit {
                        alias: alias.to_string(),
                        repo: entry.repo.clone(),
                        commit,
                    });
                }
                VerificationStatus::Verified
            }
            None => VerificationStatus::Unverified,
        };

        Ok(ResolvedAlias {
            alias: alias.to_string(),
            repo: entry.repo.clone(),
            commit,
            overridden,
            verification,
            receipt_eligible,
        })
    }

    /// Verify all pinned per-file SHA-256 digests for `alias` against `observed`.
    pub fn verify_file_digests(
        &self,
        alias: &str,
        observed: &BTreeMap<String, String>,
    ) -> Result<(), AliasLockError> {
        let entry = self.lookup(alias)?;
        for (file, expected) in &entry.file_digests {
            let actual = observed.get(file).ok_or_else(|| AliasLockError::MissingFileDigest {
                alias: alias.to_string(),
                file: file.clone(),
            })?;
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(AliasLockError::FileDigestMismatch {
                    alias: alias.to_string(),
                    file: file.clone(),
                    expected: expected.clone(),
                    actual: actual.clone(),
                });
            }
        }
        for file in observed.keys() {
            if !entry.file_digests.contains_key(file) {
                return Err(AliasLockError::UnexpectedFileDigest {
                    alias: alias.to_string(),
                    file: file.clone(),
                });
            }
        }
        Ok(())
    }
}

impl Default for AliasLockFile {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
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
}
