//! BGZF `.gzi` random-access index read, deterministic write, header-only build, and seek
//! (`BIO-GZI-001`).
//!
//! A `.gzi` index maps uncompressed byte offsets in a BGZF stream to the compressed
//! byte offsets of each BGZF block (htslib / `bgzip --index` binary format):
//! - `u64` little-endian `number_entries`
//! - `number_entries` pairs of `(compressed_offset: u64, uncompressed_offset: u64)` in
//!   little-endian order, strictly increasing in both coordinates.
//!
//! Block 0 at `(0, 0)` is implicit and never stored on disk. [`Gzi`] enforces strict
//! positivity and monotonicity by construction via [`Gzi::new`], [`read_gzi`],
//! [`Gzi::from_entries`], and [`Gzi::from_bgzf`], making [`write_gzi`] infallible and
//! deterministic. [`Gzi::from_bgzf`] scans BGZF block headers (`BC`/`BSIZE`) and trailer
//! `ISIZE` without inflating payloads or checking CRC-32 (`O(number of blocks)` memory
//! for the returned entry table and `O(1)` working scratch beyond it), refusing invalid
//! BGZF framing, missing trailing [`crate::bgzf::EOF_BLOCK`], or leading empty blocks
//! before data. [`Gzi::locate`] resolves an uncompressed byte offset to a 64-bit
//! [`crate::bgzf::VirtualOffset`].

use std::fmt;

use crate::bgzf::{
    skip_optional_header_fields, valid_bgzf_flags, BgzfError, VirtualOffset, EOF_BLOCK,
    MAX_BLOCK_PAYLOAD,
};

/// One stored `.gzi` block boundary after the implicit `(0, 0)` initial block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GziEntry {
    /// Byte offset of this BGZF block in the compressed file (`> 0`).
    pub compressed_offset: u64,
    /// Cumulative uncompressed byte offset at the start of this block (`> 0`).
    pub uncompressed_offset: u64,
}

/// A validated `.gzi` BGZF random-access index.
///
/// The internal entry table is guaranteed strictly increasing in both `compressed_offset`
/// and `uncompressed_offset`, with all stored offsets strictly greater than zero.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gzi {
    entries: Vec<GziEntry>,
}

/// A refusal while reading or constructing a `.gzi` index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GziError {
    /// Input BGZF stream failed header/framing validation during [`Gzi::from_bgzf`].
    Bgzf(BgzfError),
    /// The `.gzi` byte slice is shorter than required for the header or declared entries.
    Truncated {
        /// The field or entry count that ran past the end.
        field: &'static str,
    },
    /// Extra bytes follow the declared `number_entries` table.
    TrailingBytes {
        /// Number of unexpected trailing bytes.
        extra: usize,
    },
    /// An entry has a zero `compressed_offset` or `uncompressed_offset`.
    ///
    /// Block 0 at `(0, 0)` is implicit in `.gzi` and must not appear in the stored table.
    ZeroOffset {
        /// 0-based index of the offending entry.
        index: usize,
    },
    /// An entry fails strict monotonicity relative to the preceding entry.
    NonMonotonic {
        /// 0-based index of the offending entry (`>= 1`).
        index: usize,
    },
    /// A BGZF stream starts with one or more empty blocks before its first data block,
    /// which cannot be represented accurately in `.gzi` because `(0, 0)` is implicit.
    LeadingEmptyBlock {
        /// Compressed byte offset of the first non-empty BGZF block.
        first_data_offset: u64,
    },
}

impl GziError {
    /// Stable error code, `BIO_ERR_GZI_*`.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Bgzf(_) => "BIO_ERR_GZI_BGZF",
            Self::Truncated { .. } => "BIO_ERR_GZI_TRUNCATED",
            Self::TrailingBytes { .. } => "BIO_ERR_GZI_TRAILING_BYTES",
            Self::ZeroOffset { .. } => "BIO_ERR_GZI_ZERO_OFFSET",
            Self::NonMonotonic { .. } => "BIO_ERR_GZI_NON_MONOTONIC",
            Self::LeadingEmptyBlock { .. } => "BIO_ERR_GZI_LEADING_EMPTY_BLOCK",
        }
    }
}

impl fmt::Display for GziError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::Bgzf(inner) => write!(f, "{code}: {inner}"),
            Self::Truncated { field } => {
                write!(f, "{code}: {field} runs past the end of the GZI index")
            }
            Self::TrailingBytes { extra } => {
                write!(
                    f,
                    "{code}: {extra} unexpected trailing bytes follow the GZI index"
                )
            }
            Self::ZeroOffset { index } => write!(
                f,
                "{code}: entry {index} has a zero compressed or uncompressed offset; implicit block (0, 0) must not be stored"
            ),
            Self::NonMonotonic { index } => write!(
                f,
                "{code}: entry {index} is not strictly greater than the preceding entry in both compressed and uncompressed offsets"
            ),
            Self::LeadingEmptyBlock { first_data_offset } => write!(
                f,
                "{code}: BGZF stream has leading empty block(s) before first data block at byte {first_data_offset}"
            ),
        }
    }
}

impl std::error::Error for GziError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgzf(inner) => Some(inner),
            _ => None,
        }
    }
}

impl From<BgzfError> for GziError {
    fn from(err: BgzfError) -> Self {
        Self::Bgzf(err)
    }
}

fn validate_entries(entries: &[GziEntry]) -> Result<(), GziError> {
    let mut prev_c = 0_u64;
    let mut prev_u = 0_u64;
    for (index, entry) in entries.iter().enumerate() {
        if entry.compressed_offset == 0 || entry.uncompressed_offset == 0 {
            return Err(GziError::ZeroOffset { index });
        }
        if entry.compressed_offset <= prev_c || entry.uncompressed_offset <= prev_u {
            return Err(GziError::NonMonotonic { index });
        }
        prev_c = entry.compressed_offset;
        prev_u = entry.uncompressed_offset;
    }
    Ok(())
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    let mut buf = [0_u8; 8];
    buf.copy_from_slice(bytes);
    u64::from_le_bytes(buf)
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    let mut buf = [0_u8; 4];
    buf.copy_from_slice(bytes);
    u32::from_le_bytes(buf)
}

fn read_u16_le(bytes: &[u8]) -> u16 {
    let mut buf = [0_u8; 2];
    buf.copy_from_slice(bytes);
    u16::from_le_bytes(buf)
}

fn check_bgzf_header(slice: &[u8]) -> Result<usize, &'static str> {
    if slice.len() < 12 {
        return Err("BGZF_HEADER_SHORT");
    }
    if slice[0] != 0x1f || slice[1] != 0x8b {
        return Err("BGZF_MAGIC");
    }
    if slice[2] != 8 {
        return Err("BGZF_METHOD");
    }
    if !valid_bgzf_flags(slice[3]) {
        return Err("BGZF_FLAGS");
    }
    Ok(12 + usize::from(read_u16_le(&slice[10..12])))
}

/// Scans one BGZF block's RFC 1952 header (`BC`/`BSIZE`) and trailer `ISIZE` without
/// inflating its DEFLATE payload or verifying CRC-32.
///
/// Accepts `ISIZE <= MAX_BLOCK_PAYLOAD` (`65_536` bytes per SAMv1 §4.1 / `crate::bgzf::decompress`;
/// note `crate::bgzf::compress` chunks at `65_280` bytes so stored blocks fit within 64 KiB).
/// Returns `(compressed_block_len, uncompressed_payload_len)`.
fn scan_bgzf_block_frame(slice: &[u8], offset: usize) -> Result<(usize, usize), GziError> {
    let err = |rule: &'static str| GziError::from(BgzfError { offset, rule });
    let extra_end = check_bgzf_header(slice).map_err(err)?;
    if slice.len() < extra_end + 8 {
        return Err(err("BGZF_EXTRA_SHORT"));
    }
    let bsize = find_bc_bsize(&slice[12..extra_end]).ok_or_else(|| err("BGZF_BC_MISSING"))?;
    let block_len = usize::from(bsize) + 1;
    let valid_len = block_len >= extra_end + 8
        && block_len <= slice.len()
        && skip_optional_header_fields(slice, slice[3], extra_end, block_len - 8).is_some();
    if !valid_len {
        return Err(err("BGZF_BSIZE_INVALID"));
    }
    let isize_val = read_u32_le(&slice[block_len - 4..block_len]);
    if isize_val > MAX_BLOCK_PAYLOAD as u32 {
        return Err(err("BGZF_ISIZE_RANGE"));
    }
    Ok((block_len, isize_val as usize))
}

/// Finds the `BC` extra subfield (`SI1=b'B'`, `SI2=b'C'`, `SLEN=2`) and returns `BSIZE`.
fn find_bc_bsize(extra: &[u8]) -> Option<u16> {
    let mut pos = 0;
    while pos + 4 <= extra.len() {
        let si1 = extra[pos];
        let si2 = extra[pos + 1];
        let slen = usize::from(read_u16_le(&extra[pos + 2..pos + 4]));
        let body_start = pos + 4;
        let body_end = body_start.checked_add(slen)?;
        if body_end > extra.len() {
            return None;
        }
        if si1 == b'B' && si2 == b'C' {
            return (slen == 2).then(|| read_u16_le(&extra[body_start..body_end]));
        }
        pos = body_end;
    }
    None
}

/// Reads a binary `.gzi` index from raw bytes.
///
/// Validates exact slice length before allocating the entry vector so an untrusted
/// `number_entries` header cannot trigger over-allocation.
///
/// # Errors
///
/// Returns [`GziError::Truncated`] if fewer than 8 bytes are present or the payload is
/// shorter than `8 + 16 * number_entries`, [`GziError::TrailingBytes`] if extra bytes
/// follow the entry table, [`GziError::ZeroOffset`] if any entry has a zero offset, and
/// [`GziError::NonMonotonic`] if any entry is not strictly greater than the preceding
/// entry in both coordinates.
pub fn read_gzi(bytes: &[u8]) -> Result<Gzi, GziError> {
    if bytes.len() < 8 {
        return Err(GziError::Truncated {
            field: "number_entries",
        });
    }
    let count_u64 = read_u64_le(&bytes[..8]);
    let count = usize::try_from(count_u64).map_err(|_| GziError::Truncated { field: "entries" })?;
    let expected_len = count
        .checked_mul(16)
        .and_then(|n| n.checked_add(8))
        .ok_or(GziError::Truncated { field: "entries" })?;
    if bytes.len() < expected_len {
        return Err(GziError::Truncated { field: "entries" });
    }
    if bytes.len() > expected_len {
        return Err(GziError::TrailingBytes {
            extra: bytes.len() - expected_len,
        });
    }
    let mut entries = Vec::with_capacity(count);
    let mut pos = 8;
    for _ in 0..count {
        let compressed_offset = read_u64_le(&bytes[pos..pos + 8]);
        let uncompressed_offset = read_u64_le(&bytes[pos + 8..pos + 16]);
        entries.push(GziEntry {
            compressed_offset,
            uncompressed_offset,
        });
        pos += 16;
    }
    Gzi::from_entries(entries)
}

/// Writes a validated [`Gzi`] index in canonical htslib little-endian binary format:
/// `number_entries: u64` followed by `number_entries` `(compressed_offset: u64,
/// uncompressed_offset: u64)` pairs, omitting the implicit `(0, 0)` block.
///
/// Because [`Gzi`] enforces strict positivity and monotonicity by construction, writing
/// is infallible and deterministic (`read_gzi(&write_gzi(&gzi)) == Ok(gzi)`).
#[must_use]
pub fn write_gzi(gzi: &Gzi) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + gzi.entries.len() * 16);
    out.extend_from_slice(&(gzi.entries.len() as u64).to_le_bytes());
    for entry in &gzi.entries {
        out.extend_from_slice(&entry.compressed_offset.to_le_bytes());
        out.extend_from_slice(&entry.uncompressed_offset.to_le_bytes());
    }
    out
}

impl Gzi {
    /// Creates an empty `.gzi` index representing only the implicit `(0, 0)` initial block.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Constructs a validated [`Gzi`] from explicit block-boundary entries.
    ///
    /// # Errors
    ///
    /// Returns [`GziError::ZeroOffset`] if any entry has a zero `compressed_offset` or
    /// `uncompressed_offset`, and [`GziError::NonMonotonic`] if any entry is not strictly
    /// greater than the preceding entry in both coordinates.
    pub fn from_entries(entries: Vec<GziEntry>) -> Result<Self, GziError> {
        validate_entries(&entries)?;
        Ok(Self { entries })
    }

    /// Returns the validated stored block-boundary entries (excluding implicit `(0, 0)`).
    #[must_use]
    pub fn entries(&self) -> &[GziEntry] {
        &self.entries
    }

    /// Returns the number of stored entries (excluding implicit `(0, 0)`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no block boundaries after the implicit `(0, 0)` block are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Builds a `.gzi` index from BGZF bytes by scanning only block headers (`BC`/`BSIZE`)
    /// and trailer `ISIZE` values without inflating DEFLATE payloads or verifying CRC-32.
    ///
    /// # Trust Boundary & Memory Complexity
    ///
    /// This scanner trusts valid BGZF block framing and trailer `ISIZE` values (each
    /// range-checked to `<=` [`crate::bgzf::MAX_BLOCK_PAYLOAD`], i.e. `65_536` bytes): it
    /// does **not** decompress DEFLATE payloads or check CRC-32 checksums. A BGZF stream
    /// with corrupted payload bytes or an inaccurate `ISIZE` in `0..=65_536` will still be
    /// indexed from its headers and will only fail when inflated (for example via
    /// [`crate::bgzf::decompress`] or [`crate::bgzf::decompress_with_blocks`]). Callers
    /// indexing untrusted streams who require payload/CRC verification should validate the
    /// stream with [`crate::bgzf::decompress_with_blocks`] first.
    ///
    /// Because payloads are never inflated, working scratch memory beyond the returned
    /// `Vec<GziEntry>` is `O(1)`, and total memory is `O(number of blocks)` for the output
    /// entry table.
    ///
    /// Mid-stream empty BGZF blocks and the mandatory canonical 28-byte trailing
    /// [`crate::bgzf::EOF_BLOCK`] are skipped without emitting duplicate entries. A stream
    /// that begins with one or more empty blocks before its first data block is refused with
    /// [`GziError::LeadingEmptyBlock`], because `.gzi` omits `(0, 0)` and cannot represent a
    /// non-zero `compressed_offset` at `uncompressed_offset == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`GziError::Bgzf`] if `bytes` has invalid BGZF framing, `ISIZE > 65_536`, or
    /// lacks the canonical trailing [`crate::bgzf::EOF_BLOCK`], and
    /// [`GziError::LeadingEmptyBlock`] if empty block(s) precede the first data block.
    pub fn from_bgzf(bytes: &[u8]) -> Result<Self, GziError> {
        let mut entries = Vec::new();
        let mut offset = 0_usize;
        let mut uncompressed = 0_u64;
        let mut last_is_eof = false;

        while offset < bytes.len() {
            let (block_len, isize_val) = scan_bgzf_block_frame(&bytes[offset..], offset)?;
            last_is_eof = &bytes[offset..offset + block_len] == EOF_BLOCK.as_slice();
            if isize_val > 0 {
                if uncompressed == 0 {
                    if offset > 0 {
                        return Err(GziError::LeadingEmptyBlock {
                            first_data_offset: offset as u64,
                        });
                    }
                } else {
                    entries.push(GziEntry {
                        compressed_offset: offset as u64,
                        uncompressed_offset: uncompressed,
                    });
                }
                uncompressed += isize_val as u64;
            }
            offset += block_len;
        }
        if !last_is_eof {
            return Err(BgzfError {
                offset: bytes.len(),
                rule: "BGZF_EOF_MISSING",
            }
            .into());
        }
        Ok(Self { entries })
    }

    /// Resolves an uncompressed byte offset to `(compressed_block_offset, in_block_offset)`
    /// via binary search over the validated entry table (with implicit `(0, 0)` for offsets
    /// before the first stored entry).
    #[must_use]
    pub fn block_for(&self, uncompressed_offset: u64) -> (u64, u64) {
        let idx = self
            .entries
            .partition_point(|e| e.uncompressed_offset <= uncompressed_offset);
        if idx == 0 {
            (0, uncompressed_offset)
        } else {
            let entry = self.entries[idx - 1];
            (
                entry.compressed_offset,
                uncompressed_offset - entry.uncompressed_offset,
            )
        }
    }

    /// Resolves an uncompressed byte offset to a 64-bit BGZF [`VirtualOffset`].
    ///
    /// Mirrors [`VirtualOffset::pack`]: returns `None` if the resulting in-block offset
    /// exceeds `u16::MAX` (`65_535` bytes) or the compressed block offset exceeds the 48-bit
    /// [`crate::bgzf::MAX_COFFSET`] limit. Callers that need the unclamped
    /// `(compressed_block_offset, in_block_offset)` pair can call [`Gzi::block_for`].
    ///
    /// Note: the `.gzi` binary format does not record total uncompressed stream length, so
    /// offsets past EOF inside the final block's 64 KiB window still resolve to `Some`;
    /// callers must bounds-check against the underlying stream length when required.
    #[must_use]
    pub fn locate(&self, uncompressed_offset: u64) -> Option<VirtualOffset> {
        let (coffset, in_block) = self.block_for(uncompressed_offset);
        let uoffset = u16::try_from(in_block).ok()?;
        VirtualOffset::pack(coffset, uoffset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bgzf;

    #[test]
    fn empty_gzi_constructors_and_round_trip_as_eight_zero_bytes() {
        let gzi = Gzi::new();
        assert_eq!(gzi, Gzi::default());
        assert!(gzi.is_empty());
        assert_eq!(gzi.len(), 0);
        assert_eq!(gzi.entries(), []);

        let bytes = write_gzi(&gzi);
        assert_eq!(bytes, [0_u8; 8]);
        assert_eq!(read_gzi(&bytes).expect("read empty"), gzi);
        assert_eq!(gzi.block_for(0), (0, 0));
        assert_eq!(gzi.block_for(100), (0, 100));
        assert_eq!(gzi.locate(100), VirtualOffset::pack(0, 100));
        assert_eq!(gzi.locate(u64::from(u16::MAX) + 1), None);
    }

    #[test]
    fn wire_layout_matches_hand_derived_htslib_gzi_specification() {
        // htslib bgzf_index_dump/load binary layout:
        //   u64 LE number_entries (omitting implicit block 0 at (0, 0)),
        //   followed by number_entries * (u64 LE compressed_offset, u64 LE uncompressed_offset).
        //
        // Hand-derived 2-entry vector covering both <32-bit and >32-bit 64-bit LE values:
        //   number_entries = 2
        //   entry 0: coffset = 0x0000_0000_0000_4A2C (18_988), uoffset = 0x0000_0000_0000_FF00 (65_280)
        //   entry 1: coffset = 0x0000_0001_0203_9811,          uoffset = 0x0000_0002_0405_FE00
        const HTSLIB_WIRE_BYTES: [u8; 40] = [
            // number_entries = 2 (u64 LE)
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            // entry 0 compressed_offset = 0x0000_0000_0000_4A2C (u64 LE)
            0x2C, 0x4A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            // entry 0 uncompressed_offset = 0x0000_0000_0000_FF00 (u64 LE)
            0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            // entry 1 compressed_offset = 0x0000_0001_0203_9811 (u64 LE)
            0x11, 0x98, 0x03, 0x02, 0x01, 0x00, 0x00, 0x00,
            // entry 1 uncompressed_offset = 0x0000_0002_0405_FE00 (u64 LE)
            0x00, 0xFE, 0x05, 0x04, 0x02, 0x00, 0x00, 0x00,
        ];

        let expected = Gzi::from_entries(vec![
            GziEntry {
                compressed_offset: 0x0000_0000_0000_4A2C,
                uncompressed_offset: 0x0000_0000_0000_FF00,
            },
            GziEntry {
                compressed_offset: 0x0000_0001_0203_9811,
                uncompressed_offset: 0x0000_0002_0405_FE00,
            },
        ])
        .expect("valid entries");

        assert_eq!(expected.len(), 2);
        assert!(!expected.is_empty());
        assert_eq!(write_gzi(&expected), HTSLIB_WIRE_BYTES);

        let decoded = read_gzi(&HTSLIB_WIRE_BYTES).expect("decode htslib wire vector");
        assert_eq!(decoded, expected);
        // Implicit (0, 0) block is omitted on disk yet resolves offsets before entry 0.
        assert_eq!(decoded.locate(0), VirtualOffset::pack(0, 0));
        assert_eq!(decoded.locate(0xFEFF), VirtualOffset::pack(0, 0xFEFF));
        assert_eq!(decoded.locate(0xFF00), VirtualOffset::pack(0x4A2C, 0));
        assert_eq!(
            decoded.locate(0x0000_0002_0405_FE00 + 7),
            VirtualOffset::pack(0x0000_0001_0203_9811, 7)
        );

        // Also pin exact 24-byte wire output for a real 2-block BGZF stream (65_281 bytes):
        // Block 0: 18 header + 5 stored DEFLATE + 65_280 payload + 8 trailer = 65_311 (0xFF1F) bytes.
        // Block 1 starts at (coffset = 65_311 = 0xFF1F, uoffset = 65_280 = 0xFF00).
        const TWO_BLOCK_WIRE: [u8; 24] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // number_entries = 1
            0x1F, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // compressed_offset = 65_311
            0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // uncompressed_offset = 65_280
        ];
        let compressed = bgzf::compress(&vec![b'A'; 65_281]);
        let built = Gzi::from_bgzf(&compressed).expect("from_bgzf two-block");
        assert_eq!(write_gzi(&built), TWO_BLOCK_WIRE);
        assert_eq!(read_gzi(&TWO_BLOCK_WIRE).expect("read two-block"), built);
    }

    #[test]
    fn multi_entry_round_trip_and_locate_boundaries() {
        let gzi = Gzi::from_entries(vec![
            GziEntry {
                compressed_offset: 1000,
                uncompressed_offset: 65_280,
            },
            GziEntry {
                compressed_offset: 2050,
                uncompressed_offset: 130_560,
            },
        ])
        .expect("valid entries");
        assert_eq!(gzi.len(), 2);
        assert!(!gzi.is_empty());

        let bytes = write_gzi(&gzi);
        assert_eq!(bytes.len(), 8 + 2 * 16);
        let back = read_gzi(&bytes).expect("read");
        assert_eq!(back, gzi);
        assert_eq!(write_gzi(&back), bytes);

        assert_eq!(back.locate(0), VirtualOffset::pack(0, 0));
        assert_eq!(back.locate(65_279), VirtualOffset::pack(0, 65_279));
        assert_eq!(back.locate(65_280), VirtualOffset::pack(1000, 0));
        assert_eq!(back.locate(65_300), VirtualOffset::pack(1000, 20));
        assert_eq!(back.locate(130_559), VirtualOffset::pack(1000, 65_279));
        assert_eq!(back.locate(130_560), VirtualOffset::pack(2050, 0));
        assert_eq!(back.locate(130_565), VirtualOffset::pack(2050, 5));
        assert_eq!(back.locate(130_560 + u64::from(u16::MAX) + 1), None);
    }

    #[test]
    fn locate_returns_none_when_coffset_exceeds_48_bits() {
        let gzi = Gzi::from_entries(vec![GziEntry {
            compressed_offset: bgzf::MAX_COFFSET + 1,
            uncompressed_offset: 100,
        }])
        .expect("valid entries");
        assert_eq!(gzi.locate(100), None);
    }

    #[test]
    fn from_bgzf_builds_valid_index_and_seeks_every_block_accurately() {
        let payload: Vec<u8> = (0_usize..153_600)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        let compressed = bgzf::compress(&payload);
        let gzi = Gzi::from_bgzf(&compressed).expect("from_bgzf");
        assert_eq!(gzi.len(), 2);

        let raw = write_gzi(&gzi);
        let parsed = read_gzi(&raw).expect("read_gzi");
        assert_eq!(parsed, gzi);

        for offset in [
            0_u64, 123, 65_279, 65_280, 70_000, 130_559, 130_560, 153_599,
        ] {
            let vo = parsed.locate(offset).expect("valid virtual offset");
            let tail = bgzf::decompress(&compressed[vo.coffset() as usize..])
                .expect("decompress from block start");
            assert_eq!(
                tail[usize::from(vo.uoffset())],
                payload[offset as usize],
                "byte mismatch at uncompressed offset {offset}"
            );
        }

        let small = Gzi::from_bgzf(&bgzf::compress(b"ACGT")).expect("small");
        assert!(small.is_empty());
        let empty = Gzi::from_bgzf(&bgzf::compress(b"")).expect("empty");
        assert!(empty.is_empty());
    }

    #[test]
    fn from_bgzf_handles_explicit_midstream_empty_blocks_and_refuses_leading_empty_block() {
        let full_a = bgzf::compress(b"AAAA");
        let full_b = bgzf::compress(b"BBBB");
        let block_a = full_a
            .strip_suffix(&EOF_BLOCK)
            .expect("bgzf::compress ends with canonical EOF_BLOCK");
        let block_b = full_b
            .strip_suffix(&EOF_BLOCK)
            .expect("bgzf::compress ends with canonical EOF_BLOCK");
        assert_eq!(EOF_BLOCK.len(), 28);
        assert_eq!(block_a.len() + EOF_BLOCK.len(), full_a.len());
        assert_eq!(block_b.len() + EOF_BLOCK.len(), full_b.len());

        // Single leading empty block before first data block: refused fail-closed.
        let mut leading = EOF_BLOCK.to_vec();
        leading.extend_from_slice(block_a);
        leading.extend_from_slice(&EOF_BLOCK);
        assert_eq!(
            Gzi::from_bgzf(&leading),
            Err(GziError::LeadingEmptyBlock {
                first_data_offset: EOF_BLOCK.len() as u64,
            })
        );

        // Two consecutive leading empty blocks: refused with exact offset 56.
        let mut double_leading = EOF_BLOCK.to_vec();
        double_leading.extend_from_slice(&EOF_BLOCK);
        double_leading.extend_from_slice(block_a);
        double_leading.extend_from_slice(&EOF_BLOCK);
        assert_eq!(
            Gzi::from_bgzf(&double_leading),
            Err(GziError::LeadingEmptyBlock {
                first_data_offset: (2 * EOF_BLOCK.len()) as u64,
            })
        );

        // Explicit consecutive mid-stream empty blocks:
        // block_a + EOF_BLOCK + EOF_BLOCK + block_b + EOF_BLOCK
        let mut mid = Vec::new();
        mid.extend_from_slice(block_a);
        mid.extend_from_slice(&EOF_BLOCK);
        mid.extend_from_slice(&EOF_BLOCK);
        let expected_block_b_coffset = mid.len() as u64;
        assert_eq!(
            expected_block_b_coffset,
            (block_a.len() + 2 * EOF_BLOCK.len()) as u64
        );
        mid.extend_from_slice(block_b);
        mid.extend_from_slice(&EOF_BLOCK);
        assert_eq!(
            mid.len(),
            block_a.len() + 2 * EOF_BLOCK.len() + block_b.len() + EOF_BLOCK.len()
        );
        assert_eq!(bgzf::decompress(&mid).expect("valid BGZF"), b"AAAABBBB");

        let gzi = Gzi::from_bgzf(&mid).expect("consecutive mid-stream empty blocks valid");
        assert_eq!(
            gzi.entries(),
            &[GziEntry {
                compressed_offset: expected_block_b_coffset,
                uncompressed_offset: 4,
            }]
        );

        let expected = b"AAAABBBB";
        for (uoff, &expected_byte) in expected.iter().enumerate() {
            let vo = gzi.locate(uoff as u64).expect("valid virtual offset");
            let tail = bgzf::decompress(&mid[vo.coffset() as usize..]).expect("seek decompress");
            assert_eq!(
                tail[usize::from(vo.uoffset())],
                expected_byte,
                "mismatch at uncompressed offset {uoff}"
            );
        }
    }

    #[test]
    fn from_bgzf_header_only_boundary_and_max_block_payload_65536() {
        assert_eq!(MAX_BLOCK_PAYLOAD, 65_536);

        // Header-framed block declaring ISIZE == 65_536 (MAX_BLOCK_PAYLOAD) followed by
        // a 4-byte block and EOF_BLOCK: accepted by header-only scanner, advancing
        // uncompressed_offset by exactly 65_536.
        let mut block_max = EOF_BLOCK;
        block_max[24..28].copy_from_slice(&(MAX_BLOCK_PAYLOAD as u32).to_le_bytes());
        let block_tail = bgzf::compress(b"WXYZ");
        let mut stream = block_max.to_vec();
        stream.extend_from_slice(&block_tail);

        let gzi = Gzi::from_bgzf(&stream).expect("ISIZE == 65_536 accepted");
        assert_eq!(
            gzi.entries(),
            &[GziEntry {
                compressed_offset: block_max.len() as u64,
                uncompressed_offset: 65_536,
            }]
        );
        assert_eq!(gzi.locate(65_535), VirtualOffset::pack(0, 65_535));
        assert_eq!(
            gzi.locate(65_536),
            VirtualOffset::pack(block_max.len() as u64, 0)
        );

        // Documented trust boundary: corrupting payload bytes (breaking CRC-32 while keeping
        // BGZF header/BSIZE/ISIZE framing intact) is accepted by header-only from_bgzf and
        // caught when decompressing via bgzf::decompress.
        let mut corrupted_crc = bgzf::compress(b"ACGT");
        // Byte 23 is inside the stored DEFLATE payload ('A') of block 0 (18 header + 5 stored hdr).
        corrupted_crc[23] ^= 0xFF;
        assert!(Gzi::from_bgzf(&corrupted_crc).is_ok());
        assert!(matches!(
            bgzf::decompress(&corrupted_crc),
            Err(BgzfError {
                rule: "BGZF_CRC",
                ..
            })
        ));
    }

    #[test]
    fn from_bgzf_skips_preceding_extra_subfield_and_rejects_malformed_bc_slen() {
        // Construct a minimal BGZF block with an extra subfield "AB" (len 2) before "BC" (len 2).
        // Fixed header (12) + extra (12: AB(4+2) + BC(4+2)) + empty fixed DEFLATE (2) + trailer (8) = 34 bytes.
        let bsize: u16 = 34 - 1;
        let [blo, bhi] = bsize.to_le_bytes();
        let mut block_with_ab = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 12, 0, // fixed header, XLEN=12
            b'A', b'B', 2, 0, 0xDE, 0xAD, // non-BC subfield
            b'B', b'C', 2, 0, blo, bhi, // BC subfield
            0x03, 0x00, // empty DEFLATE block
            0, 0, 0, 0, // CRC32
            4, 0, 0, 0, // ISIZE = 4
        ];
        block_with_ab.extend_from_slice(&bgzf::compress(b"ZZZZ"));
        let gzi = Gzi::from_bgzf(&block_with_ab).expect("BC after non-BC subfield");
        assert_eq!(
            gzi.entries(),
            &[GziEntry {
                compressed_offset: 34,
                uncompressed_offset: 4,
            }]
        );

        // BC subfield with SLEN != 2 must be refused even if followed by a valid BC subfield.
        let bad_bc_slen = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 11, 0, // XLEN=11
            b'B', b'C', 1, 0, 0x00, // invalid BC with SLEN=1
            b'B', b'C', 2, 0, 32, 0, // second BC
            0x03, 0x00, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert!(matches!(
            Gzi::from_bgzf(&bad_bc_slen),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_BC_MISSING",
                ..
            }))
        ));
    }

    #[test]
    fn from_bgzf_refuses_invalid_bgzf_headers_and_missing_eof() {
        let empty = Gzi::from_bgzf(b"").expect_err("empty slice lacks EOF_BLOCK");
        assert!(matches!(
            empty,
            GziError::Bgzf(BgzfError {
                offset: 0,
                rule: "BGZF_EOF_MISSING",
            })
        ));

        let short = Gzi::from_bgzf(b"short").expect_err("short");
        assert!(matches!(
            short,
            GziError::Bgzf(BgzfError {
                rule: "BGZF_HEADER_SHORT",
                ..
            })
        ));
        let bad_magic = Gzi::from_bgzf(&[0_u8; 28]).expect_err("magic");
        assert!(matches!(
            bad_magic,
            GziError::Bgzf(BgzfError {
                rule: "BGZF_MAGIC",
                ..
            })
        ));

        let mut bad_method = EOF_BLOCK;
        bad_method[2] = 7;
        assert!(matches!(
            Gzi::from_bgzf(&bad_method),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_METHOD",
                ..
            }))
        ));

        for bad_flags in [0_u8, 0x08, 0x24, 0x44, 0x84] {
            let mut bad = EOF_BLOCK;
            bad[3] = bad_flags;
            assert!(matches!(
                Gzi::from_bgzf(&bad),
                Err(GziError::Bgzf(BgzfError {
                    rule: "BGZF_FLAGS",
                    ..
                }))
            ));
        }

        // Legal gzip flags (FTEXT | FHCRC | FEXTRA | FNAME | FCOMMENT = 0x1f) succeed;
        // unterminated FNAME inside BSIZE is refused as BGZF_BSIZE_INVALID.
        let mut flagged = bgzf::compress(b"abc");
        let opt = b"n\0c\0\x11\x22";
        let [blo, bhi] = ((flagged.len() - EOF_BLOCK.len() + opt.len() - 1) as u16).to_le_bytes();
        flagged[3] = 0x1f;
        flagged[16..18].copy_from_slice(&[blo, bhi]);
        flagged.splice(18..18, opt.iter().copied());
        assert_eq!(Gzi::from_bgzf(&flagged).expect("flagged bgzf").len(), 0);

        let mut bad_fname = EOF_BLOCK.to_vec();
        bad_fname[3] = 0x0c;
        bad_fname[18..20].copy_from_slice(b"ab");
        bad_fname.extend_from_slice(&EOF_BLOCK);
        assert!(matches!(
            Gzi::from_bgzf(&bad_fname),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_BSIZE_INVALID",
                ..
            }))
        ));

        let mut short_extra = EOF_BLOCK;
        short_extra[10] = 200;
        assert!(matches!(
            Gzi::from_bgzf(&short_extra),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_EXTRA_SHORT",
                ..
            }))
        ));

        let mut no_bc = EOF_BLOCK;
        no_bc[12] = b'X';
        assert!(matches!(
            Gzi::from_bgzf(&no_bc),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_BC_MISSING",
                ..
            }))
        ));

        let mut bad_bsize = EOF_BLOCK;
        bad_bsize[16] = 200;
        assert!(matches!(
            Gzi::from_bgzf(&bad_bsize),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_BSIZE_INVALID",
                ..
            }))
        ));

        let mut bad_isize = EOF_BLOCK;
        bad_isize[24..28].copy_from_slice(&((MAX_BLOCK_PAYLOAD as u32) + 1).to_le_bytes());
        assert!(matches!(
            Gzi::from_bgzf(&bad_isize),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_ISIZE_RANGE",
                ..
            }))
        ));

        // Valid block without trailing EOF_BLOCK
        let compressed = bgzf::compress(b"ACGT");
        let cut = &compressed[..compressed.len() - EOF_BLOCK.len()];
        assert!(matches!(
            Gzi::from_bgzf(cut),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_EOF_MISSING",
                ..
            }))
        ));
    }

    #[test]
    fn refuses_truncated_overflow_and_trailing_bytes() {
        for len in 0..8 {
            assert_eq!(
                read_gzi(&vec![0_u8; len]),
                Err(GziError::Truncated {
                    field: "number_entries"
                })
            );
        }
        let mut short = 1_u64.to_le_bytes().to_vec();
        short.extend_from_slice(&[0_u8; 15]);
        assert_eq!(
            read_gzi(&short),
            Err(GziError::Truncated { field: "entries" })
        );
        assert_eq!(
            read_gzi(&u64::MAX.to_le_bytes()),
            Err(GziError::Truncated { field: "entries" })
        );
        let mut trailing = 0_u64.to_le_bytes().to_vec();
        trailing.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            read_gzi(&trailing),
            Err(GziError::TrailingBytes { extra: 3 })
        );
    }

    #[test]
    fn refuses_zero_and_non_monotonic_entries_on_construct_and_read() {
        let bad_cases: [(Vec<GziEntry>, GziError); 6] = [
            (
                vec![GziEntry {
                    compressed_offset: 0,
                    uncompressed_offset: 100,
                }],
                GziError::ZeroOffset { index: 0 },
            ),
            (
                vec![GziEntry {
                    compressed_offset: 100,
                    uncompressed_offset: 0,
                }],
                GziError::ZeroOffset { index: 0 },
            ),
            (
                vec![
                    GziEntry {
                        compressed_offset: 100,
                        uncompressed_offset: 200,
                    },
                    GziEntry {
                        compressed_offset: 0,
                        uncompressed_offset: 400,
                    },
                ],
                GziError::ZeroOffset { index: 1 },
            ),
            (
                vec![
                    GziEntry {
                        compressed_offset: 100,
                        uncompressed_offset: 200,
                    },
                    GziEntry {
                        compressed_offset: 100,
                        uncompressed_offset: 400,
                    },
                ],
                GziError::NonMonotonic { index: 1 },
            ),
            (
                vec![
                    GziEntry {
                        compressed_offset: 100,
                        uncompressed_offset: 200,
                    },
                    GziEntry {
                        compressed_offset: 200,
                        uncompressed_offset: 200,
                    },
                ],
                GziError::NonMonotonic { index: 1 },
            ),
            (
                vec![
                    GziEntry {
                        compressed_offset: 100,
                        uncompressed_offset: 200,
                    },
                    GziEntry {
                        compressed_offset: 50,
                        uncompressed_offset: 400,
                    },
                ],
                GziError::NonMonotonic { index: 1 },
            ),
        ];

        for (entries, expected_err) in bad_cases {
            assert_eq!(
                Gzi::from_entries(entries.clone()),
                Err(expected_err.clone())
            );

            let mut raw = (entries.len() as u64).to_le_bytes().to_vec();
            for e in &entries {
                raw.extend_from_slice(&e.compressed_offset.to_le_bytes());
                raw.extend_from_slice(&e.uncompressed_offset.to_le_bytes());
            }
            assert_eq!(read_gzi(&raw), Err(expected_err));
        }
    }

    #[test]
    fn error_codes_display_from_and_source_cover_all_variants() {
        use std::error::Error as _;

        let bgzf_err = bgzf::decompress(b"bad").expect_err("bgzf err");
        let converted: GziError = bgzf_err.clone().into();
        assert_eq!(converted, GziError::Bgzf(bgzf_err));

        let cases: [(GziError, &'static str, bool); 6] = [
            (converted, "BIO_ERR_GZI_BGZF", true),
            (
                GziError::Truncated { field: "entries" },
                "BIO_ERR_GZI_TRUNCATED",
                false,
            ),
            (
                GziError::TrailingBytes { extra: 2 },
                "BIO_ERR_GZI_TRAILING_BYTES",
                false,
            ),
            (
                GziError::ZeroOffset { index: 0 },
                "BIO_ERR_GZI_ZERO_OFFSET",
                false,
            ),
            (
                GziError::NonMonotonic { index: 1 },
                "BIO_ERR_GZI_NON_MONOTONIC",
                false,
            ),
            (
                GziError::LeadingEmptyBlock {
                    first_data_offset: 28,
                },
                "BIO_ERR_GZI_LEADING_EMPTY_BLOCK",
                false,
            ),
        ];
        for (err, code, has_source) in cases {
            assert_eq!(err.code(), code);
            let msg = err.to_string();
            assert!(msg.starts_with(code), "display missing code: {msg}");
            assert_eq!(err.source().is_some(), has_source);
        }

        let zero_msg = GziError::ZeroOffset { index: 0 }.to_string();
        assert!(
            zero_msg.contains("zero") && !zero_msg.contains("strictly greater"),
            "ZeroOffset display must explain zero offset accurately: {zero_msg}"
        );
    }

    fn deterministic_payload(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.push((state & 0xFF) as u8);
        }
        out
    }

    proptest::proptest! {
        #[test]
        fn generated_valid_gzi_round_trips_and_satisfies_seek_invariants(
            deltas in proptest::collection::vec((1_u64..=100_000, 1_u64..=65_536), 0..32),
            query_uoff in 0_u64..=3_000_000,
        ) {
            let mut entries = Vec::with_capacity(deltas.len());
            let mut c = 0_u64;
            let mut u = 0_u64;
            for (dc, du) in deltas {
                c += dc;
                u += du;
                entries.push(GziEntry {
                    compressed_offset: c,
                    uncompressed_offset: u,
                });
            }
            let gzi = Gzi::from_entries(entries.clone()).expect("strictly increasing non-zero");
            proptest::prop_assert_eq!(gzi.len(), entries.len());
            proptest::prop_assert_eq!(gzi.is_empty(), entries.is_empty());

            let bytes = write_gzi(&gzi);
            proptest::prop_assert_eq!(bytes.len(), 8 + entries.len() * 16);
            let back = read_gzi(&bytes).expect("round-trip read_gzi");
            proptest::prop_assert_eq!(&back, &gzi);
            proptest::prop_assert_eq!(write_gzi(&back), bytes);

            // Exact block-boundary and predecessor invariants.
            for (i, entry) in entries.iter().enumerate() {
                proptest::prop_assert_eq!(
                    back.block_for(entry.uncompressed_offset),
                    (entry.compressed_offset, 0)
                );
                proptest::prop_assert_eq!(
                    back.locate(entry.uncompressed_offset),
                    VirtualOffset::pack(entry.compressed_offset, 0)
                );
                let prev_c = if i == 0 { 0 } else { entries[i - 1].compressed_offset };
                let prev_u = if i == 0 { 0 } else { entries[i - 1].uncompressed_offset };
                proptest::prop_assert_eq!(
                    back.block_for(entry.uncompressed_offset - 1),
                    (prev_c, entry.uncompressed_offset - 1 - prev_u)
                );
            }

            // Arbitrary offset invariant.
            let (coff, in_block) = back.block_for(query_uoff);
            let expected_vo = u16::try_from(in_block)
                .ok()
                .and_then(|uoff| VirtualOffset::pack(coff, uoff));
            proptest::prop_assert_eq!(back.locate(query_uoff), expected_vo);
            if coff == 0 {
                proptest::prop_assert_eq!(in_block, query_uoff);
                if let Some(first) = entries.first() {
                    proptest::prop_assert!(query_uoff < first.uncompressed_offset);
                }
            } else {
                let pos = entries
                    .iter()
                    .position(|e| e.compressed_offset == coff)
                    .expect("coffset must come from entries");
                let e = entries[pos];
                proptest::prop_assert_eq!(e.uncompressed_offset + in_block, query_uoff);
                if let Some(next) = entries.get(pos + 1) {
                    proptest::prop_assert!(query_uoff < next.uncompressed_offset);
                }
            }
        }

        #[test]
        fn generated_multiblock_bgzf_from_bgzf_and_locate_recover_exact_bytes(
            len in proptest::prop_oneof![
                0_usize..=1024,
                65_275_usize..=65_290,
                65_281_usize..=140_000,
            ],
            seed in proptest::arbitrary::any::<u64>(),
            raw_probes in proptest::collection::vec(proptest::arbitrary::any::<usize>(), 1..=6),
        ) {
            let payload = deterministic_payload(len, seed);
            let compressed = bgzf::compress(&payload);
            let gzi = Gzi::from_bgzf(&compressed).expect("from_bgzf on compressed stream");

            let expected_entries = if len <= 65_280 { 0 } else { (len - 1) / 65_280 };
            proptest::prop_assert_eq!(gzi.len(), expected_entries);

            let parsed = read_gzi(&write_gzi(&gzi)).expect("round-trip gzi");
            proptest::prop_assert_eq!(&parsed, &gzi);

            if len > 0 {
                let mut offsets: Vec<usize> = raw_probes.into_iter().map(|p| p % len).collect();
                offsets.push(0);
                offsets.push(len - 1);
                if len > 65_280 {
                    offsets.push(65_279);
                    offsets.push(65_280);
                }
                for off in offsets {
                    let vo = parsed.locate(off as u64).expect("in-range virtual offset");
                    let tail = bgzf::decompress(&compressed[vo.coffset() as usize..])
                        .expect("decompress from located block start");
                    proptest::prop_assert_eq!(tail[usize::from(vo.uoffset())], payload[off]);
                }
            }
        }

        #[test]
        fn structured_bgzf_header_prefixed_bytes_never_panic(
            hdr_mid in proptest::array::uniform6(proptest::arbitrary::any::<u8>()),
            include_bc in proptest::arbitrary::any::<bool>(),
            use_exact_bsize in proptest::arbitrary::any::<bool>(),
            raw_bsize in 0_u16..=96,
            isize_val in proptest::prop_oneof![
                0_u32..=65_536,
                65_537_u32..=131_072,
                proptest::arbitrary::any::<u32>(),
            ],
            extra_prefix in proptest::prop_oneof![
                proptest::strategy::Just(Vec::new()),
                proptest::collection::vec(proptest::arbitrary::any::<u8>(), 1..=12),
            ],
            body in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..=96),
            append_eof in proptest::arbitrary::any::<bool>(),
        ) {
            let mut extra = extra_prefix;
            let bc_len = if include_bc { 6 } else { 0 };
            let total_len = 12 + extra.len() + bc_len + body.len() + 8;
            let bsize = if use_exact_bsize {
                u16::try_from(total_len - 1).expect("small block")
            } else {
                raw_bsize
            };
            if include_bc {
                extra.extend_from_slice(&[b'B', b'C', 2, 0]);
                extra.extend_from_slice(&bsize.to_le_bytes());
            }
            let xlen = u16::try_from(extra.len()).expect("small extra");
            let mut stream = Vec::with_capacity(total_len + EOF_BLOCK.len());
            stream.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x04]);
            stream.extend_from_slice(&hdr_mid);
            stream.extend_from_slice(&xlen.to_le_bytes());
            stream.extend_from_slice(&extra);
            stream.extend_from_slice(&body);
            stream.extend_from_slice(&[0_u8; 4]); // CRC32 placeholder
            stream.extend_from_slice(&isize_val.to_le_bytes());
            if append_eof {
                stream.extend_from_slice(&EOF_BLOCK);
            }
            let _ = Gzi::from_bgzf(&stream);
        }

        #[test]
        fn read_gzi_and_from_bgzf_never_panic_on_arbitrary_bytes(
            data in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..256),
            n_entries in 0_u64..8,
        ) {
            let _ = read_gzi(&data);
            let _ = Gzi::from_bgzf(&data);

            // Also exercise read_gzi entry-table decoding & validation paths directly.
            let mut structured = Vec::with_capacity(8 + data.len());
            structured.extend_from_slice(&n_entries.to_le_bytes());
            structured.extend_from_slice(&data);
            let _ = read_gzi(&structured);
        }
    }
}
