//! The content-addressed output store, `<notebook dir>/.apr-nb/blobs/sha256-<64 hex>`.
//!
//! The layout `apr-cli` already uses. The store is a cache, never a requirement: a missing
//! blob is "input missing" (exit `3`), a blob whose bytes do not hash to its name is a gate
//! rejection (exit `5`).

use crate::hash::{is_sha256_hex, sha256_hex};
use crate::ExitCode;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Directory beside the notebook that holds notebook state.
pub const STATE_DIR: &str = ".apr-nb";

/// Why a blob cannot be read or written.
#[derive(Debug, Error)]
pub enum BlobError {
    /// The name is not 64 lowercase hex.
    #[error("{0:?} is not a sha256 name")]
    BadName(String),
    /// No blob with that hash.
    #[error("blob sha256-{0} is absent")]
    Missing(String),
    /// The stored bytes hash to something else.
    #[error("blob sha256-{expected} holds bytes hashing to {actual}")]
    Corrupt {
        /// The name.
        expected: String,
        /// The hash of the stored bytes.
        actual: String,
    },
    /// Filesystem error.
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl BlobError {
    /// The `apr` exit code for this error.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Missing(_) => ExitCode::InputMissing,
            Self::Corrupt { .. } => ExitCode::GateRejected,
            Self::BadName(_) => ExitCode::InputUnusable,
            Self::Io(_) => ExitCode::Unreadable,
        }
    }
}

/// A blob store rooted at a `blobs` directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobStore {
    root: PathBuf,
}

impl BlobStore {
    /// The store at `root` (the `blobs` directory itself).
    #[must_use]
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The store beside `notebook_path`: `<dir>/.apr-nb/blobs`.
    #[must_use]
    pub fn beside(notebook_path: &Path) -> Self {
        let dir = notebook_path.parent().unwrap_or_else(|| Path::new(""));
        Self::at(dir.join(STATE_DIR).join("blobs"))
    }

    /// The store's directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The path a blob named `hash` lives at.
    ///
    /// # Errors
    ///
    /// Returns [`BlobError::BadName`] unless `hash` is 64 lowercase hex.
    pub fn path_for(&self, hash: &str) -> Result<PathBuf, BlobError> {
        if !is_sha256_hex(hash) {
            return Err(BlobError::BadName(hash.to_string()));
        }
        Ok(self.root.join(format!("sha256-{hash}")))
    }

    /// True when a blob named `hash` is stored.
    #[must_use]
    pub fn contains(&self, hash: &str) -> bool {
        self.path_for(hash).is_ok_and(|p| p.is_file())
    }

    /// Store `bytes`; return their hash. Writing the same bytes twice is a no-op. The write
    /// goes to a temporary file first and is renamed in, so a reader never sees a partial
    /// blob under its final name.
    ///
    /// # Errors
    ///
    /// Returns [`BlobError::Io`] on a filesystem error.
    pub fn put(&self, bytes: &[u8]) -> Result<String, BlobError> {
        let hash = sha256_hex(bytes);
        let path = self.path_for(&hash)?;
        if path.is_file() {
            return Ok(hash);
        }
        fs::create_dir_all(&self.root)?;
        let tmp = self
            .root
            .join(format!(".tmp-sha256-{hash}-{}", std::process::id()));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &path)?;
        Ok(hash)
    }

    /// Read the blob named `hash`, re-hashing its bytes.
    ///
    /// # Errors
    ///
    /// [`BlobError::Missing`] when absent, [`BlobError::Corrupt`] when the bytes hash to
    /// something else, [`BlobError::BadName`] for a malformed name.
    pub fn get(&self, hash: &str) -> Result<Vec<u8>, BlobError> {
        let path = self.path_for(hash)?;
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(BlobError::Missing(hash.to_string()));
            }
            Err(e) => return Err(e.into()),
        };
        let actual = sha256_hex(&bytes);
        if actual != hash {
            return Err(BlobError::Corrupt {
                expected: hash.to_string(),
                actual,
            });
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beside_uses_the_spec_layout() {
        let store = BlobStore::beside(Path::new("work/cohort.nb.yaml"));
        assert_eq!(store.root(), Path::new("work/.apr-nb/blobs"));
        let h = sha256_hex(b"x");
        assert_eq!(
            store.path_for(&h).expect("path"),
            Path::new("work/.apr-nb/blobs").join(format!("sha256-{h}"))
        );
        assert_eq!(
            BlobStore::beside(Path::new("a.nb.yaml")).root(),
            Path::new(".apr-nb/blobs")
        );
    }

    #[test]
    fn put_get_round_trip_and_idempotence() {
        let dir = tempfile::tempdir().expect("tmp");
        let store = BlobStore::at(dir.path().join("blobs"));
        let h = store.put(b"hello").expect("put");
        assert_eq!(h, sha256_hex(b"hello"));
        assert!(store.contains(&h));
        assert_eq!(store.put(b"hello").expect("again"), h);
        assert_eq!(store.get(&h).expect("get"), b"hello");
        let names: Vec<_> = fs::read_dir(store.root())
            .expect("dir")
            .map(|e| e.expect("e").file_name())
            .collect();
        assert_eq!(names.len(), 1, "no temporary file left behind: {names:?}");
    }

    #[test]
    fn missing_corrupt_and_bad_names_map_to_exit_codes() {
        let dir = tempfile::tempdir().expect("tmp");
        let store = BlobStore::at(dir.path());
        let absent = sha256_hex(b"absent");
        let err = store.get(&absent).expect_err("missing");
        assert!(matches!(err, BlobError::Missing(_)));
        assert_eq!(err.exit_code(), ExitCode::InputMissing);
        assert!(!store.contains(&absent));

        let h = store.put(b"original").expect("put");
        fs::write(store.path_for(&h).expect("p"), b"tampered").expect("write");
        let err = store.get(&h).expect_err("corrupt");
        assert!(matches!(err, BlobError::Corrupt { .. }));
        assert_eq!(err.exit_code(), ExitCode::GateRejected);

        for bad in ["", "../etc/passwd", &h.to_uppercase()] {
            let err = store.get(bad).expect_err("bad name");
            assert_eq!(err.exit_code(), ExitCode::InputUnusable, "{bad}");
            assert!(!store.contains(bad));
        }
    }

    #[test]
    fn io_error_maps_to_unreadable() {
        let err = BlobError::Io(io::Error::other("x"));
        assert_eq!(err.exit_code(), ExitCode::Unreadable);
    }
}
