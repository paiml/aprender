//! Named-entry container (APR-NB-001 OPEN-2, R291i).
//!
//! A self-describing, self-verifying bundle of named byte blobs. Layout:
//!
//! ```text
//! [0..64)   header: magic "APRE" | version u32 LE | index_offset u64 LE | index_len u64 LE | zero pad
//! entries   each starts at a 64-byte aligned offset, zero padded between
//! index     JSON array of {name, media_type, sha256, offset, length}, 64-byte aligned
//! ```
//!
//! Every entry carries its own SHA-256 (lowercase hex). A reader checks the hash
//! on every [`EntryContainer::get`]; [`EntryContainer::verify_all`] checks all.
//! A flipped byte in any entry is rejected; the other entries stay readable.

use crate::error::{AprFormatError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Entry and index alignment in bytes (matches the v2 tensor alignment).
pub const ENTRY_ALIGNMENT: usize = 64;
/// Container magic.
pub const ENTRY_MAGIC: [u8; 4] = *b"APRE";
/// Container version.
pub const ENTRY_VERSION: u32 = 1;
const HEADER_LEN: usize = 64;
const MAX_INDEX_LEN: u64 = 16 * 1024 * 1024;

/// SHA-256 of `bytes` as 64 lowercase hex digits.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn fmt_err(message: impl Into<String>) -> AprFormatError {
    AprFormatError::FormatError {
        message: message.into(),
    }
}

/// One named entry of the index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryInfo {
    /// Unique entry name.
    pub name: String,
    /// Media type (e.g. `application/yaml`).
    pub media_type: String,
    /// SHA-256 of the payload, 64 lowercase hex.
    pub sha256: String,
    /// Payload offset from the start of the container; a multiple of 64.
    pub offset: u64,
    /// Payload length in bytes.
    pub length: u64,
}

fn pad_to(buf: &mut Vec<u8>) {
    while buf.len() % ENTRY_ALIGNMENT != 0 {
        buf.push(0);
    }
}

/// Builds a container in memory.
#[derive(Debug, Default)]
pub struct EntryContainerWriter {
    body: Vec<u8>,
    entries: Vec<EntryInfo>,
}

impl EntryContainerWriter {
    /// Empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            body: vec![0u8; HEADER_LEN],
            entries: Vec::new(),
        }
    }

    /// Add a named entry. Duplicate or empty names are rejected.
    ///
    /// # Errors
    /// Returns a format error on an empty or duplicate name.
    pub fn add(&mut self, name: &str, media_type: &str, bytes: &[u8]) -> Result<()> {
        if name.is_empty() {
            return Err(fmt_err("entry name is empty"));
        }
        if self.entries.iter().any(|e| e.name == name) {
            return Err(fmt_err(format!("duplicate entry name: {name}")));
        }
        pad_to(&mut self.body);
        let offset = self.body.len() as u64;
        self.body.extend_from_slice(bytes);
        self.entries.push(EntryInfo {
            name: name.to_string(),
            media_type: media_type.to_string(),
            sha256: sha256_hex(bytes),
            offset,
            length: bytes.len() as u64,
        });
        Ok(())
    }

    /// Finish: append the index and fill the header.
    ///
    /// # Errors
    /// Returns a serialization error if the index cannot be encoded.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        pad_to(&mut self.body);
        let index = serde_json::to_vec(&self.entries)
            .map_err(|e| AprFormatError::Serialization(e.to_string()))?;
        let index_offset = self.body.len() as u64;
        self.body.extend_from_slice(&index);
        self.body[0..4].copy_from_slice(&ENTRY_MAGIC);
        self.body[4..8].copy_from_slice(&ENTRY_VERSION.to_le_bytes());
        self.body[8..16].copy_from_slice(&index_offset.to_le_bytes());
        self.body[16..24].copy_from_slice(&(index.len() as u64).to_le_bytes());
        Ok(self.body)
    }
}

fn read_header(bytes: &[u8]) -> Result<(u64, u64)> {
    if bytes.len() < HEADER_LEN || bytes[0..4] != ENTRY_MAGIC {
        return Err(fmt_err("not a named-entry container"));
    }
    let word = |r: std::ops::Range<usize>| -> Result<[u8; 8]> {
        bytes[r].try_into().map_err(|_| fmt_err("header"))
    };
    let version = u32::from_le_bytes(bytes[4..8].try_into().map_err(|_| fmt_err("header"))?);
    if version != ENTRY_VERSION {
        return Err(fmt_err(format!(
            "unsupported entry-container version {version}"
        )));
    }
    Ok((
        u64::from_le_bytes(word(8..16)?),
        u64::from_le_bytes(word(16..24)?),
    ))
}

fn check_entry(e: &EntryInfo, index_offset: u64) -> Result<(u64, u64)> {
    if e.offset % ENTRY_ALIGNMENT as u64 != 0 {
        return Err(fmt_err(format!("entry {} is not 64-byte aligned", e.name)));
    }
    let end = e
        .offset
        .checked_add(e.length)
        .ok_or_else(|| fmt_err("entry range overflows"))?;
    if e.offset < HEADER_LEN as u64 || end > index_offset {
        return Err(fmt_err(format!("entry {} out of bounds", e.name)));
    }
    Ok((e.offset, end))
}

fn check_entries(entries: &[EntryInfo], index_offset: u64) -> Result<()> {
    let mut spans: Vec<(u64, u64, &str)> = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        if entries[..i].iter().any(|p| p.name == e.name) {
            return Err(fmt_err(format!("duplicate entry name: {}", e.name)));
        }
        let (start, end) = check_entry(e, index_offset)?;
        spans.push((start, end, &e.name));
    }
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(fmt_err(format!(
                "entries {} and {} overlap",
                w[0].2, w[1].2
            )));
        }
    }
    Ok(())
}

/// A parsed container borrowing its bytes.
#[derive(Debug)]
pub struct EntryContainer<'a> {
    bytes: &'a [u8],
    entries: Vec<EntryInfo>,
}

impl<'a> EntryContainer<'a> {
    /// Parse and structurally validate (magic, bounds, alignment, no overlap,
    /// unique names). Payload hashes are checked by `get` / `verify_all`.
    ///
    /// # Errors
    /// Returns a format error on any structural violation.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (ioff, ilen) = read_header(bytes)?;
        let iend = ioff
            .checked_add(ilen)
            .ok_or_else(|| fmt_err("index range overflows"))?;
        if ilen > MAX_INDEX_LEN || iend > bytes.len() as u64 || ioff < HEADER_LEN as u64 {
            return Err(fmt_err("index out of bounds (truncated container?)"));
        }
        if ioff % ENTRY_ALIGNMENT as u64 != 0 {
            return Err(fmt_err("index is not 64-byte aligned"));
        }
        let entries: Vec<EntryInfo> = serde_json::from_slice(&bytes[ioff as usize..iend as usize])
            .map_err(|e| fmt_err(format!("bad index: {e}")))?;
        check_entries(&entries, ioff)?;
        Ok(Self { bytes, entries })
    }

    /// The index, in write order.
    #[must_use]
    pub fn entries(&self) -> &[EntryInfo] {
        &self.entries
    }

    /// Look up one entry's index record.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&EntryInfo> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Read one entry's payload, verifying its SHA-256.
    ///
    /// # Errors
    /// Returns an error if the entry is absent or its hash does not match.
    pub fn get(&self, name: &str) -> Result<&'a [u8]> {
        let e = self
            .entry(name)
            .ok_or_else(|| fmt_err(format!("no entry named {name}")))?;
        let payload = &self.bytes[e.offset as usize..(e.offset + e.length) as usize];
        if sha256_hex(payload) != e.sha256 {
            return Err(fmt_err(format!("entry {name}: SHA-256 mismatch")));
        }
        Ok(payload)
    }

    /// Verify every entry's SHA-256.
    ///
    /// # Errors
    /// Returns the first mismatching entry.
    pub fn verify_all(&self) -> Result<()> {
        for e in &self.entries {
            self.get(&e.name)?;
        }
        Ok(())
    }
}
