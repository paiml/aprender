//! Content-addressed `/v1/files` store with SHA-256 verification (`#8662` PR 16).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Allowed `purpose` values for `/v1/files` uploads.
pub const ALLOWED_PURPOSES: [&str; 3] = ["fine-tune", "eval", "assistants"];

/// Metadata record for a stored file uploaded via `POST /v1/files`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadedFileRecord {
    /// Assigned unique file identifier (`file-<n>`).
    pub id: String,
    /// Validated basename of the uploaded file.
    pub filename: String,
    /// Declared OpenAI-compatible file purpose.
    pub purpose: String,
    /// Payload size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 digest of the payload.
    pub sha256: String,
    /// Unix timestamp in seconds when uploaded.
    pub created_at: u64,
}

/// In-memory SHA-256 content-addressed store for `/v1/files` uploads.
#[derive(Debug, Clone)]
pub struct FilesStore {
    max_bytes: usize,
    by_id: BTreeMap<String, UploadedFileRecord>,
    by_sha: BTreeMap<String, String>,
    next_seq: u64,
}

impl FilesStore {
    /// Creates an empty store enforcing a maximum payload size `max_bytes`.
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            by_id: BTreeMap::new(),
            by_sha: BTreeMap::new(),
            next_seq: 1,
        }
    }

    /// Registers an uploaded file payload, deduplicating identical SHA-256 + purpose uploads.
    pub fn upload(
        &mut self,
        filename: &str,
        purpose: &str,
        payload: &[u8],
        created_at: u64,
    ) -> Result<UploadedFileRecord, String> {
        validate_filename(filename)?;
        if !ALLOWED_PURPOSES.contains(&purpose) {
            return Err(format!("unsupported file purpose: '{purpose}'"));
        }
        if payload.is_empty() {
            return Err("file payload must not be empty".into());
        }
        if payload.len() > self.max_bytes {
            return Err(format!(
                "file size {} exceeds max_bytes {}",
                payload.len(),
                self.max_bytes
            ));
        }
        let sha256 = sha256_hex(payload);
        let dedup_key = format!("{purpose}:{sha256}");
        if let Some(existing_id) = self.by_sha.get(&dedup_key) {
            if let Some(rec) = self.by_id.get(existing_id) {
                return Ok(rec.clone());
            }
        }
        let id = format!("file-{}", self.next_seq);
        self.next_seq += 1;
        let rec = UploadedFileRecord {
            id: id.clone(),
            filename: filename.to_string(),
            purpose: purpose.to_string(),
            bytes: payload.len() as u64,
            sha256,
            created_at,
        };
        self.by_sha.insert(dedup_key, id.clone());
        self.by_id.insert(id, rec.clone());
        Ok(rec)
    }

    /// Looks up a stored file record by `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&UploadedFileRecord> {
        self.by_id.get(id)
    }

    /// Lists all stored file records ordered by `id`.
    #[must_use]
    pub fn list(&self) -> Vec<&UploadedFileRecord> {
        self.by_id.values().collect()
    }
}

fn validate_filename(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 255
        || name.contains(['/', '\\', '\0'])
        || name == "."
        || name.contains("..")
    {
        return Err(format!("unsafe filename refused: '{name}'"));
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(out, "{b:02x}");
    }
    out
}
