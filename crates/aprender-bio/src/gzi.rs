//! BGZF `.gzi` random-access index read, deterministic write, header-only build, and seek
//! (`BIO-GZI-001`).
//!
//! A `.gzi` index maps uncompressed byte offsets in a BGZF stream to the compressed
//! byte offsets of each BGZF block (HTSlib / `bgzip -r` binary format):
//! - `u64` little-endian `number_entries`
//! - `number_entries` pairs of `(compressed_offset: u64, uncompressed_offset: u64)` in
//!   little-endian order, strictly increasing in both coordinates.
//!
//! Block 0 at `(0, 0)` is implicit and never stored on disk. [`Gzi`] enforces strict
//! monotonicity and positivity by construction via [`read_gzi`], [`Gzi::from_entries`],
//! and [`Gzi::from_bgzf`]. [`Gzi::from_bgzf`] scans BGZF block headers and `ISIZE`
//! trailers directly in `O(1)` extra memory without decompressing payloads, refusing
//! invalid BGZF framing or leading empty blocks before data. [`Gzi::locate`] resolves an
//! uncompressed byte offset to a 64-bit [`crate::bgzf::VirtualOffset`].

use std::fmt;

use crate::bgzf::{BgzfError, VirtualOffset, EOF_BLOCK, MAX_BLOCK_PAYLOAD};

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

/// A refusal while reading, writing, constructing, or building a `.gzi` index.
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
    /// An entry has a zero offset or fails strict monotonicity relative to the previous entry.
    NonMonotonic {
        /// 0-based index of the offending entry.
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
            Self::NonMonotonic { index } => write!(
                f,
                "{code}: entry {index} is not strictly increasing in compressed and uncompressed offsets"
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

fn validate_entries(entries: &[GziEntry]) -> Result<(), GziError> {
    let mut prev_c = 0_u64;
    let mut prev_u = 0_u64;
    for (index, entry) in entries.iter().enumerate() {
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

/// Scans one BGZF block's header and trailer without decompressing its DEFLATE payload.
/// Returns `(compressed_block_len, uncompressed_payload_len)`.
fn scan_bgzf_block_frame(slice: &[u8], offset: usize) -> Result<(usize, usize), GziError> {
    let err = |rule: &'static str| GziError::Bgzf(BgzfError { offset, rule });
    if slice.len() < 12 {
        return Err(err("BGZF_HEADER_SHORT"));
    }
    if slice[0] != 0x1f || slice[1] != 0x8b {
        return Err(err("BGZF_MAGIC"));
    }
    if slice[2] != 8 {
        return Err(err("BGZF_METHOD"));
    }
    if slice[3] != 4 {
        return Err(err("BGZF_FLAGS"));
    }
    let xlen = usize::from(read_u16_le(&slice[10..12]));
    let header_end = 12 + xlen;
    if slice.len() < header_end + 8 {
        return Err(err("BGZF_EXTRA_SHORT"));
    }
    let bsize = find_bc_bsize(&slice[12..header_end]).ok_or_else(|| err("BGZF_BC_MISSING"))?;
    let block_len = usize::from(bsize) + 1;
    if block_len < header_end + 8 || block_len > slice.len() {
        return Err(err("BGZF_BSIZE_INVALID"));
    }
    let isize_val = read_u32_le(&slice[block_len - 4..block_len]) as usize;
    if isize_val > MAX_BLOCK_PAYLOAD {
        return Err(err("BGZF_ISIZE_RANGE"));
    }
    Ok((block_len, isize_val))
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
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            return Some(read_u16_le(&extra[body_start..body_end]));
        }
        pos = body_end;
    }
    None
}

/// Reads a binary `.gzi` index from raw bytes.
///
/// # Errors
///
/// Returns [`GziError::Truncated`] if fewer than 8 bytes are present or the payload is
/// shorter than `8 + 16 * number_entries`, [`GziError::TrailingBytes`] if extra bytes
/// follow the entry table, and [`GziError::NonMonotonic`] if any entry has a zero offset
/// or is not strictly greater than the preceding entry in both coordinates.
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

/// Writes a `.gzi` index in canonical little-endian binary format.
///
/// # Errors
///
/// Returns [`GziError::NonMonotonic`] if the invariant is violated (unreachable for
/// validated [`Gzi`] instances).
pub fn write_gzi(gzi: &Gzi) -> Result<Vec<u8>, GziError> {
    validate_entries(&gzi.entries)?;
    let mut out = Vec::with_capacity(8 + gzi.entries.len() * 16);
    out.extend_from_slice(&(gzi.entries.len() as u64).to_le_bytes());
    for entry in &gzi.entries {
        out.extend_from_slice(&entry.compressed_offset.to_le_bytes());
        out.extend_from_slice(&entry.uncompressed_offset.to_le_bytes());
    }
    Ok(out)
}

impl Gzi {
    /// Constructs a validated [`Gzi`] from explicit block-boundary entries.
    ///
    /// # Errors
    ///
    /// Returns [`GziError::NonMonotonic`] if any entry has a zero offset or is not strictly
    /// greater than the preceding entry in both `compressed_offset` and
    /// `uncompressed_offset`.
    pub fn from_entries(entries: Vec<GziEntry>) -> Result<Self, GziError> {
        validate_entries(&entries)?;
        Ok(Self { entries })
    }

    /// Returns the validated stored block-boundary entries (excluding implicit `(0, 0)`).
    #[must_use]
    pub fn entries(&self) -> &[GziEntry] {
        &self.entries
    }

    /// Builds a `.gzi` index from BGZF bytes by scanning only block headers (`BC`/`BSIZE`)
    /// and `ISIZE` trailers in `O(1)` extra memory (no DEFLATE payload decompression).
    ///
    /// Mid-stream empty BGZF blocks and the canonical 28-byte trailing [`crate::bgzf::EOF_BLOCK`]
    /// are skipped without emitting duplicate entries. A stream that begins with one or more
    /// empty blocks before its first data block is refused with
    /// [`GziError::LeadingEmptyBlock`], because `.gzi` omits `(0, 0)` and cannot represent a
    /// non-zero `compressed_offset` at `uncompressed_offset == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`GziError::Bgzf`] if `bytes` has invalid BGZF framing or lacks the canonical
    /// trailing [`crate::bgzf::EOF_BLOCK`], and [`GziError::LeadingEmptyBlock`] if empty block(s)
    /// precede the first data block.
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
            return Err(GziError::Bgzf(BgzfError {
                offset: bytes.len(),
                rule: "BGZF_EOF_MISSING",
            }));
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
    /// Returns `None` if the resulting in-block offset exceeds `u16::MAX` (65,535 bytes)
    /// or the compressed block offset exceeds the 48-bit [`crate::bgzf::MAX_COFFSET`] limit.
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
    fn empty_gzi_round_trips_as_eight_zero_bytes() {
        let gzi = Gzi::default();
        assert!(gzi.entries().is_empty());
        let bytes = write_gzi(&gzi).expect("write empty");
        assert_eq!(bytes, [0_u8; 8]);
        assert_eq!(read_gzi(&bytes).expect("read empty"), gzi);
        assert_eq!(gzi.block_for(0), (0, 0));
        assert_eq!(gzi.block_for(100), (0, 100));
        assert_eq!(gzi.locate(100), VirtualOffset::pack(0, 100));
        assert_eq!(gzi.locate(u64::from(u16::MAX) + 1), None);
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
        let bytes = write_gzi(&gzi).expect("write");
        assert_eq!(bytes.len(), 8 + 2 * 16);
        let back = read_gzi(&bytes).expect("read");
        assert_eq!(back, gzi);
        assert_eq!(write_gzi(&back).expect("deterministic rewrite"), bytes);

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
        assert_eq!(gzi.entries().len(), 2);

        let raw = write_gzi(&gzi).expect("write_gzi");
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
        assert!(small.entries().is_empty());
        let empty = Gzi::from_bgzf(&bgzf::compress(b"")).expect("empty");
        assert!(empty.entries().is_empty());
    }

    #[test]
    fn from_bgzf_handles_midstream_empty_block_and_refuses_leading_empty_block() {
        let block_a = bgzf::compress(b"AAAA");
        let block_b = bgzf::compress(b"BBBB");
        // Leading empty block (EOF_BLOCK) followed by data block_a: refused fail-closed.
        let mut leading = EOF_BLOCK.to_vec();
        leading.extend_from_slice(&block_a);
        assert_eq!(
            Gzi::from_bgzf(&leading),
            Err(GziError::LeadingEmptyBlock {
                first_data_offset: EOF_BLOCK.len() as u64,
            })
        );

        // Mid-stream empty block between block_a and block_b: skipped, block_b indexed cleanly.
        let mut mid = block_a.clone();
        mid.extend_from_slice(&block_b);
        let gzi = Gzi::from_bgzf(&mid).expect("mid-stream empty block valid");
        assert_eq!(
            gzi.entries(),
            &[GziEntry {
                compressed_offset: block_a.len() as u64,
                uncompressed_offset: 4,
            }]
        );
        let vo = gzi.locate(5).expect("locate into second data block");
        let tail = bgzf::decompress(&mid[vo.coffset() as usize..]).expect("seek decompress");
        assert_eq!(tail[usize::from(vo.uoffset())], b'B');
    }

    #[test]
    fn from_bgzf_refuses_invalid_bgzf_headers_and_missing_eof() {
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

        let mut bad_flags = EOF_BLOCK;
        bad_flags[3] = 0;
        assert!(matches!(
            Gzi::from_bgzf(&bad_flags),
            Err(GziError::Bgzf(BgzfError {
                rule: "BGZF_FLAGS",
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
        let bad_cases: [(Vec<GziEntry>, usize); 5] = [
            (
                vec![GziEntry {
                    compressed_offset: 0,
                    uncompressed_offset: 100,
                }],
                0,
            ),
            (
                vec![GziEntry {
                    compressed_offset: 100,
                    uncompressed_offset: 0,
                }],
                0,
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
                1,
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
                1,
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
                1,
            ),
        ];

        for (entries, bad_idx) in bad_cases {
            assert_eq!(
                Gzi::from_entries(entries.clone()),
                Err(GziError::NonMonotonic { index: bad_idx })
            );

            let mut raw = (entries.len() as u64).to_le_bytes().to_vec();
            for e in &entries {
                raw.extend_from_slice(&e.compressed_offset.to_le_bytes());
                raw.extend_from_slice(&e.uncompressed_offset.to_le_bytes());
            }
            assert_eq!(
                read_gzi(&raw),
                Err(GziError::NonMonotonic { index: bad_idx })
            );
        }
    }

    #[test]
    fn error_codes_display_and_source_cover_all_variants() {
        use std::error::Error as _;

        let bgzf_err = bgzf::decompress(b"bad").expect_err("bgzf err");
        let cases: [(GziError, &'static str, bool); 5] = [
            (GziError::Bgzf(bgzf_err), "BIO_ERR_GZI_BGZF", true),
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
    }

    proptest::proptest! {
        #[test]
        fn read_gzi_and_from_bgzf_never_panic_on_arbitrary_bytes(data in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..256)) {
            let _ = read_gzi(&data);
            let _ = Gzi::from_bgzf(&data);
        }
    }
}
