//! BGZF `.gzi` random-access index read, deterministic write, build, and seek (`BIO-GZI-001`).
//!
//! A `.gzi` index maps uncompressed byte offsets in a BGZF stream to the compressed
//! byte offsets of each BGZF block (HTSlib / `bgzip -r` binary format):
//! - `u64` little-endian `number_entries`
//! - `number_entries` pairs of `(compressed_offset: u64, uncompressed_offset: u64)` in
//!   little-endian order, strictly increasing in both coordinates.
//!
//! Block 0 at `(0, 0)` is implicit and never stored on disk. [`read_gzi`] refuses
//! truncated, trailing-byte, zero-offset, or non-monotonic tables by stable error code.
//! [`write_gzi`] is a pure function of its input, [`Gzi::from_bgzf`] constructs a `.gzi`
//! index directly from BGZF bytes via [`bgzf::decompress_with_blocks`], and
//! [`Gzi::locate`] resolves an uncompressed offset to a 64-bit [`bgzf::VirtualOffset`].

use std::fmt;

use crate::bgzf::{self, BgzfError, VirtualOffset};

/// One stored `.gzi` block boundary after the implicit `(0, 0)` initial block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GziEntry {
    /// Byte offset of this BGZF block in the compressed file (`> 0`).
    pub compressed_offset: u64,
    /// Cumulative uncompressed byte offset at the start of this block (`> 0`).
    pub uncompressed_offset: u64,
}

/// A parsed or constructed `.gzi` BGZF random-access index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gzi {
    /// Stored block boundaries after implicit `(0, 0)`, strictly increasing in both offsets.
    pub entries: Vec<GziEntry>,
}

/// A refusal while reading, writing, or building a `.gzi` index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GziError {
    /// Input BGZF stream failed validation during [`Gzi::from_bgzf`].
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
                write!(f, "{code}: {extra} unexpected trailing bytes follow the GZI index")
            }
            Self::NonMonotonic { index } => write!(
                f,
                "{code}: entry {index} is not strictly increasing in compressed and uncompressed offsets"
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
    validate_entries(&entries)?;
    Ok(Gzi { entries })
}

/// Writes a `.gzi` index in canonical little-endian binary format.
///
/// # Errors
///
/// Returns [`GziError::NonMonotonic`] if any entry has a zero offset or is not strictly
/// increasing in both `compressed_offset` and `uncompressed_offset`.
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
    /// Builds a `.gzi` index from a valid BGZF byte stream.
    ///
    /// Records the `(compressed_offset, uncompressed_offset)` start of every non-empty
    /// block whose uncompressed start offset is strictly positive (the initial block at
    /// `(0, 0)` is implicit per the `.gzi` format, and empty blocks including the 28-byte
    /// EOF block are omitted).
    ///
    /// # Errors
    ///
    /// Returns [`GziError::Bgzf`] if `bytes` is not a valid BGZF stream.
    pub fn from_bgzf(bytes: &[u8]) -> Result<Self, GziError> {
        let (_payload, spans) = bgzf::decompress_with_blocks(bytes).map_err(GziError::Bgzf)?;
        let mut entries = Vec::new();
        let mut uncompressed = 0_u64;
        for span in spans {
            if span.uncompressed_len > 0 {
                if uncompressed > 0 {
                    entries.push(GziEntry {
                        compressed_offset: span.coffset as u64,
                        uncompressed_offset: uncompressed,
                    });
                }
                uncompressed += span.uncompressed_len as u64;
            }
        }
        Ok(Self { entries })
    }

    /// Resolves an uncompressed byte offset to `(compressed_block_offset, in_block_offset)`.
    ///
    /// Uses binary search over `self.entries` (with implicit `(0, 0)` for offsets before
    /// the first stored entry). Requires `self.entries` to be sorted in ascending
    /// `uncompressed_offset` order, as enforced by [`read_gzi`], [`write_gzi`], and
    /// [`Self::from_bgzf`].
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
    /// or the compressed block offset exceeds the 48-bit [`bgzf::MAX_COFFSET`] limit.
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

    #[test]
    fn empty_gzi_round_trips_as_eight_zero_bytes() {
        let gzi = Gzi::default();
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
        let gzi = Gzi {
            entries: vec![
                GziEntry {
                    compressed_offset: 1000,
                    uncompressed_offset: 65_280,
                },
                GziEntry {
                    compressed_offset: 2050,
                    uncompressed_offset: 130_560,
                },
            ],
        };
        let bytes = write_gzi(&gzi).expect("write");
        assert_eq!(bytes.len(), 8 + 2 * 16);
        let back = read_gzi(&bytes).expect("read");
        assert_eq!(back, gzi);
        assert_eq!(write_gzi(&back).expect("deterministic rewrite"), bytes);

        // Block 0: [0, 65280)
        assert_eq!(back.locate(0), VirtualOffset::pack(0, 0));
        assert_eq!(back.locate(65_279), VirtualOffset::pack(0, 65_279));
        // Block 1: [65280, 130560)
        assert_eq!(back.locate(65_280), VirtualOffset::pack(1000, 0));
        assert_eq!(back.locate(65_300), VirtualOffset::pack(1000, 20));
        assert_eq!(back.locate(130_559), VirtualOffset::pack(1000, 65_279));
        // Block 2: [130560, ..)
        assert_eq!(back.locate(130_560), VirtualOffset::pack(2050, 0));
        assert_eq!(back.locate(130_565), VirtualOffset::pack(2050, 5));
        // Exceeding u16::MAX within last block returns None
        assert_eq!(back.locate(130_560 + u64::from(u16::MAX) + 1), None);
    }

    #[test]
    fn locate_returns_none_when_coffset_exceeds_48_bits() {
        let gzi = Gzi {
            entries: vec![GziEntry {
                compressed_offset: bgzf::MAX_COFFSET + 1,
                uncompressed_offset: 100,
            }],
        };
        assert_eq!(gzi.locate(100), None);
    }

    #[test]
    fn from_bgzf_builds_valid_index_and_seeks_every_block_accurately() {
        // 150 KiB payload spans 3 BGZF blocks (65,280 + 65,280 + 23,040) + EOF block.
        let payload: Vec<u8> = (0_usize..153_600)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        let compressed = bgzf::compress(&payload);
        let gzi = Gzi::from_bgzf(&compressed).expect("from_bgzf");
        assert_eq!(gzi.entries.len(), 2);

        // Round-trip the built index through binary GZI serialization.
        let raw = write_gzi(&gzi).expect("write_gzi");
        let parsed = read_gzi(&raw).expect("read_gzi");
        assert_eq!(parsed, gzi);

        // Seek into each of the 3 blocks and decompress from coffset to verify exact byte.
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

        // Single-block and empty BGZF streams yield zero stored GZI entries.
        let small = Gzi::from_bgzf(&bgzf::compress(b"ACGT")).expect("small");
        assert!(small.entries.is_empty());
        let empty = Gzi::from_bgzf(&bgzf::compress(b"")).expect("empty");
        assert!(empty.entries.is_empty());
    }

    #[test]
    fn from_bgzf_refuses_invalid_bgzf() {
        let e = Gzi::from_bgzf(b"not-bgzf").expect_err("invalid bgzf");
        assert!(matches!(e, GziError::Bgzf(_)));
    }

    #[test]
    fn refuses_truncated_overflow_and_trailing_bytes() {
        // Header shorter than 8 bytes
        for len in 0..8 {
            assert_eq!(
                read_gzi(&vec![0_u8; len]),
                Err(GziError::Truncated {
                    field: "number_entries"
                })
            );
        }
        // Declares 1 entry but provides only 8 + 15 bytes
        let mut short = 1_u64.to_le_bytes().to_vec();
        short.extend_from_slice(&[0_u8; 15]);
        assert_eq!(
            read_gzi(&short),
            Err(GziError::Truncated { field: "entries" })
        );
        // Count multiplication overflow (u64::MAX)
        assert_eq!(
            read_gzi(&u64::MAX.to_le_bytes()),
            Err(GziError::Truncated { field: "entries" })
        );
        // Extra trailing bytes after valid table
        let mut trailing = 0_u64.to_le_bytes().to_vec();
        trailing.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            read_gzi(&trailing),
            Err(GziError::TrailingBytes { extra: 3 })
        );
    }

    #[test]
    fn refuses_zero_and_non_monotonic_entries_on_read_and_write() {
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
            let gzi = Gzi {
                entries: entries.clone(),
            };
            assert_eq!(
                write_gzi(&gzi),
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
        let cases: [(GziError, &'static str, bool); 4] = [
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
        fn read_gzi_never_panics_on_arbitrary_bytes(data in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..256)) {
            let _ = read_gzi(&data);
        }
    }
}
