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
    (7..=40).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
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
