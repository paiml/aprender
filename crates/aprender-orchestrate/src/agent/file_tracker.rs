//! [`Transport`]-backed file observation tracker preventing blind overwrites,
//! external-modification clobbers, and stale post-shell writes.
//!
//! Enforces three fail-closed invariants:
//! 1. New file creation is governed by [`FileCreatePolicy`].
//! 2. Existing files may only be overwritten if previously read in the current
//!    `shell_generation` AND their on-disk BLAKE3 digest still matches.
//! 3. Any shell execution via [`FileTracker::exec_shell`] unconditionally
//!    advances `shell_generation` (even on non-zero exit, timeout, or error),
//!    forcing re-read before subsequent writes.

use crate::agent::transport::{
    ExecRequest, ExecResult, FileStat, Transport, TransportError, WorkspacePath,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Policy governing creation of new (previously non-existent) workspace files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileCreatePolicy {
    /// Forbid creating any new file; only modifying observed existing files is allowed.
    Deny,
    /// Allow creating new files anywhere inside the workspace.
    AllowAll,
    /// Allow creating new files only at or beneath one of the listed workspace prefixes.
    AllowPrefixes(Vec<WorkspacePath>),
}

impl FileCreatePolicy {
    /// Returns `true` if creating a new file at `path` is permitted by this policy.
    #[must_use]
    pub fn allows(&self, path: &WorkspacePath) -> bool {
        match self {
            Self::Deny => false,
            Self::AllowAll => true,
            Self::AllowPrefixes(prefixes) => {
                prefixes.iter().any(|prefix| path.starts_with_prefix(prefix))
            }
        }
    }
}

/// Errors returned by [`FileTracker`] operations.
#[derive(Debug, thiserror::Error)]
pub enum FileTrackerError {
    /// Attempted to overwrite an existing file that has not been read yet.
    #[error("cannot overwrite existing file '{0}' without reading it first")]
    UnreadExistingFile(WorkspacePath),
    /// Attempted to overwrite a file whose observation predates a shell execution.
    #[error(
        "observation for '{path}' is stale after shell execution \
         (observed gen {observed_generation}, current gen {current_generation})"
    )]
    StaleAfterShell {
        /// Path with stale observation.
        path: WorkspacePath,
        /// Shell generation when the file was last read or written.
        observed_generation: u64,
        /// Current shell generation.
        current_generation: u64,
    },
    /// On-disk BLAKE3 digest no longer matches the observed digest.
    #[error("file '{0}' was modified externally since last observation")]
    ExternalModification(WorkspacePath),
    /// Creating a new file at this path is forbidden by [`FileCreatePolicy`].
    #[error("file creation policy denied path '{0}'")]
    PolicyDenied(WorkspacePath),
    /// Monotonic shell generation counter reached `u64::MAX`.
    #[error("shell generation counter overflow")]
    GenerationOverflow,
    /// Underlying [`Transport`] error.
    #[error(transparent)]
    Transport(#[from] TransportError),
}

/// Snapshot of a file observed via [`FileTracker::read`] or written via [`FileTracker::write`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedFile {
    /// BLAKE3 digest of the observed contents.
    pub content_blake3: [u8; 32],
    /// Observed byte length.
    pub len: u64,
    /// Shell generation at the time of observation.
    pub generation: u64,
}

/// Tracks read/write observations and shell generations over a [`Transport`].
pub struct FileTracker {
    transport: Arc<dyn Transport>,
    create_policy: FileCreatePolicy,
    observed: BTreeMap<WorkspacePath, ObservedFile>,
    shell_generation: u64,
}

impl FileTracker {
    /// Construct a new [`FileTracker`] backed by `transport` with `create_policy`.
    #[must_use]
    pub fn new(transport: Arc<dyn Transport>, create_policy: FileCreatePolicy) -> Self {
        Self { transport, create_policy, observed: BTreeMap::new(), shell_generation: 0 }
    }

    /// Borrow the underlying [`Transport`].
    #[must_use]
    pub fn transport(&self) -> &Arc<dyn Transport> {
        &self.transport
    }

    /// Borrow the active [`FileCreatePolicy`].
    #[must_use]
    pub const fn create_policy(&self) -> &FileCreatePolicy {
        &self.create_policy
    }

    /// Current monotonic shell generation counter.
    #[must_use]
    pub const fn shell_generation(&self) -> u64 {
        self.shell_generation
    }

    /// Inspect the recorded observation for `path`, if any.
    #[must_use]
    pub fn observed(&self, path: &WorkspacePath) -> Option<&ObservedFile> {
        self.observed.get(path)
    }

    /// Read `path` through the transport and record its BLAKE3 digest at the
    /// current `shell_generation`.
    pub async fn read(
        &mut self,
        path: &WorkspacePath,
        max_bytes: usize,
    ) -> Result<Vec<u8>, FileTrackerError> {
        let bytes = self.transport.read_file(path, max_bytes).await?;
        let digest = *blake3::hash(&bytes).as_bytes();
        self.observed.insert(
            path.clone(),
            ObservedFile {
                content_blake3: digest,
                len: bytes.len() as u64,
                generation: self.shell_generation,
            },
        );
        Ok(bytes)
    }

    /// Write `content` to `path` after enforcing creation policy and
    /// read-before-write / shell-freshness / external-modification checks.
    pub async fn write(
        &mut self,
        path: &WorkspacePath,
        content: &[u8],
    ) -> Result<FileStat, FileTrackerError> {
        match self.transport.stat_file(path).await? {
            None => {
                if !self.create_policy.allows(path) {
                    return Err(FileTrackerError::PolicyDenied(path.clone()));
                }
                let stat = self.transport.write_file(path, content, true).await?;
                self.observed.insert(
                    path.clone(),
                    ObservedFile {
                        content_blake3: stat.content_blake3,
                        len: stat.len,
                        generation: self.shell_generation,
                    },
                );
                Ok(stat)
            }
            Some(existing_stat) => {
                let Some(obs) = self.observed.get(path) else {
                    return Err(FileTrackerError::UnreadExistingFile(path.clone()));
                };
                if obs.generation != self.shell_generation {
                    return Err(FileTrackerError::StaleAfterShell {
                        path: path.clone(),
                        observed_generation: obs.generation,
                        current_generation: self.shell_generation,
                    });
                }
                if existing_stat.content_blake3 != obs.content_blake3 {
                    return Err(FileTrackerError::ExternalModification(path.clone()));
                }
                let new_stat = self.transport.write_file(path, content, false).await?;
                self.observed.insert(
                    path.clone(),
                    ObservedFile {
                        content_blake3: new_stat.content_blake3,
                        len: new_stat.len,
                        generation: self.shell_generation,
                    },
                );
                Ok(new_stat)
            }
        }
    }

    /// Execute a command via the transport and ALWAYS advance `shell_generation`
    /// (even on non-zero exit, timeout, or transport error) so all prior file
    /// observations become stale until re-read.
    pub async fn exec_shell(&mut self, req: ExecRequest) -> Result<ExecResult, FileTrackerError> {
        let next_gen =
            self.shell_generation.checked_add(1).ok_or(FileTrackerError::GenerationOverflow)?;
        let res = self.transport.exec(req).await;
        self.shell_generation = next_gen;
        res.map_err(FileTrackerError::from)
    }

    /// Explicitly invalidate all cached file observations, forcing a fresh
    /// [`FileTracker::read`] before overwriting any existing file.
    pub fn invalidate_all(&mut self) {
        self.observed.clear();
    }
}

#[cfg(test)]
#[path = "file_tracker_tests.rs"]
mod tests;
