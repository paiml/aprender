//! 64-byte little-endian `.aprtok` header codec and token dtype definitions.
//! Layout: magic(8) | version(2) | dtype(2) | flags(4) | tokens(8) | docs(8) | blake3(32).

use super::{Blake3Digest, PretrainError, Result};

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
