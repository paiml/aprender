//! Writer for `.aprtok` binary token shards (64-byte header + vocab hash + tokens + doc index).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use super::aprtok::{
    AprtokHeader, TokenDtype, APRTOK_HEADER_BYTES, APRTOK_MAGIC, APRTOK_VERSION, VOCAB_HASH_BYTES,
};
use super::{Blake3Digest, PretrainError, Result, TokenId};

impl AprtokHeader {
    /// Serializes header into its exact 64-byte little-endian representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; APRTOK_HEADER_BYTES] {
        let mut buf = [0u8; APRTOK_HEADER_BYTES];
        buf[0..8].copy_from_slice(&APRTOK_MAGIC);
        buf[8..10].copy_from_slice(&self.version.to_le_bytes());
        buf[10..12].copy_from_slice(&(self.dtype as u16).to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.token_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.doc_count.to_le_bytes());
        buf[32..64].copy_from_slice(&self.blake3_digest);
        buf
    }

    /// Parses and validates a 64-byte `.aprtok` header.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < APRTOK_HEADER_BYTES {
            return Err(PretrainError::InvalidConfig(format!(
                "truncated .aprtok header: {} < {APRTOK_HEADER_BYTES}",
                bytes.len()
            )));
        }
        if bytes[0..8] != APRTOK_MAGIC {
            return Err(PretrainError::InvalidConfig("invalid .aprtok magic".into()));
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != APRTOK_VERSION {
            return Err(PretrainError::InvalidConfig(format!(
                "unsupported .aprtok version {version} (expected {APRTOK_VERSION})"
            )));
        }
        let dtype = TokenDtype::from_u16(u16::from_le_bytes([bytes[10], bytes[11]]))?;
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let token_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap_or([0; 8]));
        let doc_count = u64::from_le_bytes(bytes[24..32].try_into().unwrap_or([0; 8]));
        let mut blake3_digest = [0u8; 32];
        blake3_digest.copy_from_slice(&bytes[32..64]);
        Ok(Self { version, dtype, flags, token_count, doc_count, blake3_digest })
    }
}

/// Writes an `.aprtok` shard file atomically flushed and returns its payload BLAKE3 digest.
pub fn write_aprtok(
    path: &Path,
    dtype: TokenDtype,
    vocab_hash: Blake3Digest,
    tokens: &[TokenId],
    doc_offsets: &[u64],
) -> Result<Blake3Digest> {
    if doc_offsets.is_empty() || doc_offsets[0] != 0 {
        return Err(PretrainError::InvalidConfig(
            "doc_offsets must be non-empty and start at 0".into(),
        ));
    }
    for pair in doc_offsets.windows(2) {
        if pair[1] <= pair[0] || pair[1] > tokens.len() as u64 {
            return Err(PretrainError::InvalidConfig(
                "doc_offsets must be strictly increasing and <= token_count".into(),
            ));
        }
    }
    let cap = VOCAB_HASH_BYTES + tokens.len() * dtype.byte_width() + doc_offsets.len() * 8;
    let mut payload = Vec::with_capacity(cap);
    payload.extend_from_slice(&vocab_hash);
    match dtype {
        TokenDtype::U16 => {
            for &tok in tokens {
                let id = u16::try_from(tok).map_err(|_| {
                    PretrainError::InvalidConfig(format!("token {tok} exceeds u16::MAX"))
                })?;
                payload.extend_from_slice(&id.to_le_bytes());
            }
        }
        TokenDtype::U32 => {
            for &tok in tokens {
                payload.extend_from_slice(&tok.to_le_bytes());
            }
        }
    }
    for &off in doc_offsets {
        payload.extend_from_slice(&off.to_le_bytes());
    }
    let digest = *blake3::hash(&payload).as_bytes();
    let header = AprtokHeader {
        version: APRTOK_VERSION,
        dtype,
        flags: 0,
        token_count: tokens.len() as u64,
        doc_count: doc_offsets.len() as u64,
        blake3_digest: digest,
    };
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&header.to_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()?;
    writer.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(digest)
}
