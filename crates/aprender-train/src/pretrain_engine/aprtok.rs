//! Zero-copy memory-mapped `.aprtok` binary token shard reader.
//! Payload `[64..]`: vocab_hash(32) | packed LE tokens | `doc_count * 8` LE u64 doc offsets.

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use super::aprtok_header::VOCAB_HASH_BYTES;
pub use super::aprtok_header::{
    AprtokHeader, TokenDtype, APRTOK_HEADER_BYTES, APRTOK_MAGIC, APRTOK_VERSION,
};
use super::{Blake3Digest, PretrainError, Result, TokenId};

/// Zero-copy memory-mapped `.aprtok` shard reader with BLAKE3 integrity verification.
#[derive(Debug)]
pub struct AprtokShard {
    path: PathBuf,
    header: AprtokHeader,
    vocab_hash: Blake3Digest,
    tokens_offset: usize,
    docs_offset: usize,
    mmap: Mmap,
}

impl AprtokShard {
    /// Opens, memory-maps, and verifies an `.aprtok` shard file.
    #[allow(unsafe_code)]
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: `.aprtok` shards are immutable read-only artifacts once written;
        // exact byte length, doc table monotonicity, and BLAKE3 digest are verified below.
        let mmap = unsafe { Mmap::map(&file)? };
        let header = AprtokHeader::from_bytes(&mmap)?;
        let (tokens_offset, docs_offset, expected_len) = compute_layout(&header)?;
        if mmap.len() != expected_len {
            return Err(PretrainError::InvalidConfig(format!(
                "corrupt .aprtok size for {}: expected {expected_len}, got {}",
                path.display(),
                mmap.len()
            )));
        }
        let mut vocab_hash = [0u8; 32];
        vocab_hash.copy_from_slice(&mmap[APRTOK_HEADER_BYTES..tokens_offset]);
        let shard =
            Self { path: path.to_path_buf(), header, vocab_hash, tokens_offset, docs_offset, mmap };
        shard.verify_digest()?;
        shard.validate_doc_offsets()?;
        Ok(shard)
    }

    /// Recomputes and verifies the BLAKE3 digest over the memory-mapped payload.
    pub fn verify_digest(&self) -> Result<()> {
        let actual = *blake3::hash(&self.mmap[APRTOK_HEADER_BYTES..]).as_bytes();
        if actual != self.header.blake3_digest {
            return Err(PretrainError::DigestMismatch {
                path: self.path.display().to_string(),
                expected: hex::encode(self.header.blake3_digest),
                actual: hex::encode(actual),
            });
        }
        Ok(())
    }

    fn validate_doc_offsets(&self) -> Result<()> {
        let doc_count = self.header.doc_count as usize;
        if doc_count == 0 || self.read_doc_offset(0) != 0 {
            return Err(PretrainError::InvalidConfig(
                "doc_offsets must be non-empty and start at 0".into(),
            ));
        }
        let mut prev = 0u64;
        for idx in 1..doc_count {
            let cur = self.read_doc_offset(idx);
            if cur <= prev || cur > self.header.token_count {
                return Err(PretrainError::InvalidConfig(
                    "doc_offsets must be strictly increasing and <= token_count".into(),
                ));
            }
            prev = cur;
        }
        Ok(())
    }

    fn read_doc_offset(&self, idx: usize) -> u64 {
        let s = self.docs_offset + idx * 8;
        u64::from_le_bytes(self.mmap[s..s + 8].try_into().unwrap_or([0; 8]))
    }

    #[must_use]
    pub fn header(&self) -> &AprtokHeader {
        &self.header
    }
    #[must_use]
    pub fn vocab_hash(&self) -> Blake3Digest {
        self.vocab_hash
    }
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.header.token_count as usize
    }

    /// Zero-copy read of token at `index`.
    pub fn token_at(&self, index: usize) -> Result<TokenId> {
        if index >= self.token_count() {
            return Err(PretrainError::CursorOutOfBounds(format!(
                "token index {index} >= {}",
                self.token_count()
            )));
        }
        let start = self.tokens_offset + index * self.header.dtype.byte_width();
        Ok(match self.header.dtype {
            TokenDtype::U16 => {
                u32::from(u16::from_le_bytes([self.mmap[start], self.mmap[start + 1]]))
            }
            TokenDtype::U32 => u32::from_le_bytes([
                self.mmap[start],
                self.mmap[start + 1],
                self.mmap[start + 2],
                self.mmap[start + 3],
            ]),
        })
    }

    /// Returns the 0-based document index owning `token_index` via binary search.
    #[must_use]
    pub fn doc_id_at(&self, token_index: usize) -> u32 {
        let doc_count = self.header.doc_count as usize;
        let (target, mut lo, mut hi) = (token_index as u64, 0usize, doc_count);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self.read_doc_offset(mid) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo as u32
    }
}

fn compute_layout(header: &AprtokHeader) -> Result<(usize, usize, usize)> {
    let token_count = usize::try_from(header.token_count)
        .map_err(|_| PretrainError::InvalidConfig("token_count exceeds usize".into()))?;
    let _ = u32::try_from(header.doc_count)
        .map_err(|_| PretrainError::InvalidConfig("doc_count exceeds u32::MAX".into()))?;
    let doc_count = usize::try_from(header.doc_count)
        .map_err(|_| PretrainError::InvalidConfig("doc_count exceeds usize".into()))?;
    let tok_bytes = token_count
        .checked_mul(header.dtype.byte_width())
        .ok_or_else(|| PretrainError::InvalidConfig("token size overflow".into()))?;
    let doc_bytes = doc_count
        .checked_mul(8)
        .ok_or_else(|| PretrainError::InvalidConfig("doc table overflow".into()))?;
    let tokens_offset = APRTOK_HEADER_BYTES + VOCAB_HASH_BYTES;
    let docs_offset = tokens_offset
        .checked_add(tok_bytes)
        .ok_or_else(|| PretrainError::InvalidConfig("docs_offset overflow".into()))?;
    let expected_len = docs_offset
        .checked_add(doc_bytes)
        .ok_or_else(|| PretrainError::InvalidConfig("shard length overflow".into()))?;
    Ok((tokens_offset, docs_offset, expected_len))
}
