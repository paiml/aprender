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
#[path = "alias_lock_tests.rs"]
mod tests;
