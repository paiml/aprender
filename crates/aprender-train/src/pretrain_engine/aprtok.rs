//! Zero-copy memory-mapped `.aprtok` binary token shard reader and 64-byte header.
//! 64-byte LE header: magic(8) | version(2) | dtype(2) | flags(4) | tokens(8) | docs(8) | blake3(32).
//! Payload `[64..]`: vocab_hash(32) | packed LE tokens | `doc_count * 8` LE u64 doc offsets.

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use super::{Blake3Digest, PretrainError, Result, TokenId};

/// 8-byte `.aprtok` magic prefix.
pub const APRTOK_MAGIC: [u8; 8] = *b"APRTOK\0\0";
/// Fixed `.aprtok` header size in bytes.
pub const APRTOK_HEADER_BYTES: usize = 64;
/// Current `.aprtok` format version.
pub const APRTOK_VERSION: u16 = 1;
/// Payload prefix holding the 32-byte tokenizer vocabulary hash.
pub(crate) const VOCAB_HASH_BYTES: usize = 32;

/// Packed token ID storage width inside `.aprtok` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum TokenDtype {
    /// 16-bit unsigned token IDs (vocab <= 65,536).
    U16 = 1,
    /// 32-bit unsigned token IDs.
    U32 = 2,
}

impl TokenDtype {
    /// Byte width per stored token.
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    pub(crate) fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            1 => Ok(Self::U16),
            2 => Ok(Self::U32),
            other => Err(PretrainError::InvalidConfig(format!(
                "unsupported .aprtok dtype {other} (expected 1=u16 or 2=u32)"
            ))),
        }
    }
}

/// Parsed 64-byte `.aprtok` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AprtokHeader {
    pub version: u16,
    pub dtype: TokenDtype,
    pub flags: u32,
    pub token_count: u64,
    pub doc_count: u64,
    pub blake3_digest: Blake3Digest,
}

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
        // exact byte length and BLAKE3 digest are verified immediately below.
        let mmap = unsafe { Mmap::map(&file)? };
        let header = AprtokHeader::from_bytes(&mmap)?;
        let tok_bytes = (header.token_count as usize)
            .checked_mul(header.dtype.byte_width())
            .ok_or_else(|| PretrainError::InvalidConfig("token size overflow".into()))?;
        let doc_bytes = (header.doc_count as usize)
            .checked_mul(8)
            .ok_or_else(|| PretrainError::InvalidConfig("doc table overflow".into()))?;
        let tokens_offset = APRTOK_HEADER_BYTES + VOCAB_HASH_BYTES;
        let docs_offset = tokens_offset
            .checked_add(tok_bytes)
            .ok_or_else(|| PretrainError::InvalidConfig("docs_offset overflow".into()))?;
        let expected_len = docs_offset
            .checked_add(doc_bytes)
            .ok_or_else(|| PretrainError::InvalidConfig("shard length overflow".into()))?;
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
        if doc_count <= 1 {
            return 0;
        }
        let (target, mut lo, mut hi) = (token_index as u64, 0usize, doc_count);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let s = self.docs_offset + mid * 8;
            let off = u64::from_le_bytes(self.mmap[s..s + 8].try_into().unwrap_or([0; 8]));
            if off <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo as u32
    }
}
