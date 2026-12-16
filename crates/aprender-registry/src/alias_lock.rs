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
}

/// Immutable alias lockfile mapping alias names to pinned commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasLockFile {
    /// Lockfile schema version (must equal [`ALIAS_LOCK_SCHEMA`]).
    pub schema_version: u32,
    /// Map of alias name -> pinned commit metadata.
    pub entries: BTreeMap<String, PinnedAlias>,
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

    /// Resolve `alias`, using its pinned commit unless `revision_override` is given.
    ///
    /// When `known_commits` is provided, verifies the target commit exists before
    /// any download begins and returns [`AliasLockError::MissingCommit`] naming the alias.
    pub fn resolve(
        &self,
        alias: &str,
        revision_override: Option<&str>,
        known_commits: Option<&BTreeSet<String>>,
    ) -> Result<ResolvedAlias, AliasLockError> {
        if self.schema_version != ALIAS_LOCK_SCHEMA {
            return Err(AliasLockError::UnsupportedSchema(self.schema_version));
        }
        let entry = self
            .entries
            .get(alias)
            .ok_or_else(|| AliasLockError::UnknownAlias(alias.to_string()))?;

        let (commit, overridden) = match revision_override.map(str::trim).filter(|s| !s.is_empty())
        {
            Some(rev) => (rev.to_string(), true),
            None => {
                if !is_hex_commit(&entry.commit) {
                    return Err(AliasLockError::InvalidCommit {
                        alias: alias.to_string(),
                        commit: entry.commit.clone(),
                    });
                }
                (entry.commit.clone(), false)
            }
        };

        if let Some(known) = known_commits {
            if !known.contains(&commit) {
                return Err(AliasLockError::MissingCommit {
                    alias: alias.to_string(),
                    repo: entry.repo.clone(),
                    commit,
                });
            }
        }

        Ok(ResolvedAlias { alias: alias.to_string(), repo: entry.repo.clone(), commit, overridden })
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

    #[test]
    fn i06_rejects_short_and_uppercase_commit_shas() {
        for bad in ["deadbeef", "ABCDEF0123456789ABCDEF0123456789ABCDEF01"] {
            let mut lock = AliasLockFile::new();
            lock.entries.insert(
                "qwen3-0.6b".to_string(),
                PinnedAlias {
                    repo: "Qwen/Qwen3-0.6B-GGUF".to_string(),
                    commit: bad.to_string(),
                    sha256: None,
                },
            );
            let err = lock
                .resolve("qwen3-0.6b", None, None)
                .expect_err("short or uppercase SHA must be rejected");
            assert_eq!(
                err,
                AliasLockError::InvalidCommit {
                    alias: "qwen3-0.6b".to_string(),
                    commit: bad.to_string(),
                }
            );
        }
    }
}
