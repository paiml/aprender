//! Tabix index (`.tbi`) read, deterministic write, and region query (SAMv1 §6, `BIO-TBI-001`).
//!
//! A TBI file is a BGZF-compressed index over a tabix-sorted text file (SAM, VCF, BED or
//! generic tab-delimited). Its payload is a header naming the columns, the reference
//! names, and then one per-reference index with the BAI layout: bins, chunks, pseudo-bin
//! 37450 (lifted into [`RefMetadata`]) and a linear index. The payload may end with an
//! optional `n_no_coor` count of lines that have no coordinate.
//!
//! [`read_tbi`] refuses any layout it cannot account for, by error code. [`write_tbi`]
//! is a pure function of its input, so reading its output gives back the same [`Tbi`].
//! [`Tbi::query_chunks`] resolves a chromosome name and answers "which chunks may hold
//! lines overlapping `[beg, end)`" with the same `reg2bins` + linear-index pruning and
//! chunk merge as BAI.

use std::collections::BTreeSet;
use std::fmt;

use crate::bai::{merge_chunks, min_offset, reg2bins, Bin, Chunk, RefMetadata, VirtualOffset};
use crate::bgzf::{self, BgzfError};

/// `TBI\1`.
const MAGIC: [u8; 4] = *b"TBI\x01";
/// Largest regular bin id in the 6-level BAI/TBI binning scheme (`0..=37448`; SAMv1 §5.3/§6).
const MAX_REGULAR_BIN: u32 = 37_448;
/// Bin id of the pseudo-bin that carries per-reference mapping statistics.
const PSEUDO_BIN: u32 = 37_450;
/// Format flag: coordinates are 0-based and half-open.
const FLAG_ZERO_BASED: i32 = 0x10000;

/// Validates `TbiHeader` fields against SAMv1 §6:
/// - `format` low 16 bits in `0..=2` (`0` generic, `1` SAM, `2` VCF) and only `FLAG_ZERO_BASED` (`0x10000`) allowed in high bits;
/// - `col_seq >= 1`, `col_beg >= 1`, `col_end >= 0`, `meta` in `0..=255`, `skip >= 0`.
fn validate_header(h: TbiHeader) -> Result<(), TbiError> {
    let bad_bits = h.format & !(0xFFFF | FLAG_ZERO_BASED);
    if bad_bits != 0 || !(0..=2).contains(&h.kind()) {
        return Err(TbiError::InvalidHeader {
            field: "format",
            value: h.format,
        });
    }
    if h.col_seq < 1 {
        return Err(TbiError::InvalidHeader {
            field: "col_seq",
            value: h.col_seq,
        });
    }
    if h.col_beg < 1 {
        return Err(TbiError::InvalidHeader {
            field: "col_beg",
            value: h.col_beg,
        });
    }
    if h.col_end < 0 {
        return Err(TbiError::InvalidHeader {
            field: "col_end",
            value: h.col_end,
        });
    }
    if !(0..=255).contains(&h.meta) {
        return Err(TbiError::InvalidHeader {
            field: "meta",
            value: h.meta,
        });
    }
    if h.skip < 0 {
        return Err(TbiError::InvalidHeader {
            field: "skip",
            value: h.skip,
        });
    }
    Ok(())
}

/// The fixed header of a TBI index: which columns of the indexed text hold the
/// sequence name and the coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TbiHeader {
    /// Format: the low 16 bits are the kind (`0` generic, `1` SAM, `2` VCF); bit
    /// `0x10000` marks 0-based half-open coordinates.
    pub format: i32,
    /// 1-based column of the sequence name.
    pub col_seq: i32,
    /// 1-based column of the begin coordinate.
    pub col_beg: i32,
    /// 1-based column of the end coordinate (`0` when the format has none).
    pub col_end: i32,
    /// Comment character as an integer (`b'#'` = 35), or `0` for none.
    pub meta: i32,
    /// Number of lines to skip at the top of the file.
    pub skip: i32,
}

impl TbiHeader {
    /// The format kind: `0` generic, `1` SAM, `2` VCF.
    #[must_use]
    pub fn kind(self) -> i32 {
        self.format & 0xFFFF
    }

    /// Whether coordinates are 0-based and half-open.
    #[must_use]
    pub fn zero_based(self) -> bool {
        (self.format & FLAG_ZERO_BASED) != 0
    }
}

/// One reference sequence's index: bins, linear index, and optional pseudo-bin statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TbiRefIndex {
    /// The regular bins, in stored order (pseudo-bin excluded).
    pub bins: Vec<Bin>,
    /// The linear index: one virtual offset per 16 KiB window.
    pub intervals: Vec<VirtualOffset>,
    /// The pseudo-bin statistics, when the index carries them.
    pub metadata: Option<RefMetadata>,
}

/// A whole TBI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tbi {
    /// The column layout of the indexed text.
    pub header: TbiHeader,
    /// Reference sequence names; `names[i]` names reference id `i`.
    pub names: Vec<String>,
    /// One index per reference, in reference-id order.
    pub refs: Vec<TbiRefIndex>,
    /// Count of lines with no coordinate (the optional trailing `u64`).
    pub n_no_coor: Option<u64>,
}

/// A refusal while reading, writing, or querying a TBI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TbiError {
    /// The payload does not start with `TBI\1`.
    BadMagic,
    /// The file is not valid BGZF; the inner error names the rule and byte offset.
    Bgzf(BgzfError),
    /// A field needs more bytes than the payload holds.
    Truncated {
        /// The field that ran past the end.
        field: &'static str,
    },
    /// A count that must be non-negative is negative.
    NegativeCount {
        /// The count's field name.
        field: &'static str,
        /// The stored value.
        value: i32,
    },
    /// The reference-name table does not hold exactly `n_ref` names.
    NameCount {
        /// The number of references the index declares.
        n_ref: usize,
        /// The number of names found (reader) or supplied (writer).
        n_names: usize,
    },
    /// The name table ends in the middle of a name (no terminating NUL).
    NameUnterminated,
    /// A reference name is not valid UTF-8.
    NameNotUtf8,
    /// A reference name contains a NUL byte, which the writer refuses.
    NameNul {
        /// The reference id of the offending name.
        index: usize,
    },
    /// A header field violates SAMv1 §6 bounds (`format`, `col_seq`, `col_beg`, `col_end`, `meta`, `skip`).
    InvalidHeader {
        /// The offending header field name.
        field: &'static str,
        /// The offending value.
        value: i32,
    },
    /// A reference name is empty (`""`).
    EmptyName {
        /// The reference id of the empty name.
        index: usize,
    },
    /// A reference name appears more than once in the name table.
    DuplicateName {
        /// The duplicated reference name.
        name: String,
    },
    /// A regular bin id is outside `0..=37448`.
    BinRange {
        /// The reference the bin belongs to.
        ref_id: usize,
        /// The offending bin id.
        bin: u32,
    },
    /// A regular bin id appears more than once in one reference.
    DuplicateBin {
        /// The reference the bin belongs to.
        ref_id: usize,
        /// The duplicated bin id.
        bin: u32,
    },
    /// Pseudo-bin 37450 appears more than once in one reference.
    DuplicatePseudoBin {
        /// The reference holding the duplicate pseudo-bin.
        ref_id: usize,
    },
    /// A chunk's begin virtual offset is after its end.
    ChunkOrder {
        /// The reference the chunk belongs to.
        ref_id: usize,
        /// The bin holding the chunk.
        bin: u32,
    },
    /// The pseudo-bin 37450 has the wrong chunk count, is duplicated, or (writer side)
    /// appears among the regular bins.
    PseudoBin {
        /// The reference the pseudo-bin belongs to.
        ref_id: usize,
        /// The chunk count that was found.
        n_chunk: usize,
    },
    /// Bytes follow the index's optional trailing `n_no_coor` field.
    TrailingBytes {
        /// How many extra bytes follow.
        extra: usize,
    },
    /// A length does not fit its 32-bit on-disk count (writer side).
    TooLarge {
        /// The field whose count overflowed.
        field: &'static str,
    },
    /// A query named a chromosome the index does not hold.
    UnknownChrom {
        /// The requested name.
        chrom: String,
    },
    /// A query starts at or past the largest addressable coordinate, `2^29`.
    BegOutOfRange {
        /// The requested begin coordinate.
        beg: u32,
        /// The first coordinate the index cannot address.
        max: u32,
    },
}

impl TbiError {
    /// The stable error code, `BIO_ERR_TBI_*`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::BadMagic => "BIO_ERR_TBI_MAGIC",
            Self::Bgzf(_) => "BIO_ERR_TBI_BGZF",
            Self::Truncated { .. } => "BIO_ERR_TBI_TRUNCATED",
            Self::NegativeCount { .. } => "BIO_ERR_TBI_NEGATIVE_COUNT",
            Self::NameCount { .. } => "BIO_ERR_TBI_NAME_COUNT",
            Self::NameUnterminated => "BIO_ERR_TBI_NAME_UNTERMINATED",
            Self::NameNotUtf8 => "BIO_ERR_TBI_NAME_UTF8",
            Self::NameNul { .. } => "BIO_ERR_TBI_NAME_NUL",
            Self::InvalidHeader { .. } => "BIO_ERR_TBI_HEADER",
            Self::EmptyName { .. } => "BIO_ERR_TBI_EMPTY_NAME",
            Self::DuplicateName { .. } => "BIO_ERR_TBI_DUPLICATE_NAME",
            Self::BinRange { .. } => "BIO_ERR_TBI_BIN_RANGE",
            Self::DuplicateBin { .. } => "BIO_ERR_TBI_DUPLICATE_BIN",
            Self::DuplicatePseudoBin { .. } => "BIO_ERR_TBI_DUPLICATE_PSEUDO_BIN",
            Self::ChunkOrder { .. } => "BIO_ERR_TBI_CHUNK_ORDER",
            Self::PseudoBin { .. } => "BIO_ERR_TBI_PSEUDO_BIN",
            Self::TrailingBytes { .. } => "BIO_ERR_TBI_TRAILING_BYTES",
            Self::TooLarge { .. } => "BIO_ERR_TBI_TOO_LARGE",
            Self::UnknownChrom { .. } => "BIO_ERR_TBI_UNKNOWN_CHROM",
            Self::BegOutOfRange { .. } => "BIO_ERR_TBI_BEG_RANGE",
        }
    }
}

impl fmt::Display for TbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::BadMagic => write!(f, "{code}: payload does not start with TBI\\1"),
            Self::Bgzf(inner) => write!(f, "{code}: {inner}"),
            Self::Truncated { field } => write!(f, "{code}: {field} runs past the end of the index"),
            Self::NegativeCount { field, value } => write!(f, "{code}: {field} is negative ({value})"),
            Self::NameCount { n_ref, n_names } => {
                write!(f, "{code}: {n_names} reference names for {n_ref} references")
            }
            Self::NameUnterminated => write!(f, "{code}: a reference name is not NUL-terminated"),
            Self::NameNotUtf8 => write!(f, "{code}: a reference name is not valid UTF-8"),
            Self::NameNul { index } => write!(f, "{code}: reference name {index} contains a NUL byte"),
            Self::InvalidHeader { field, value } => {
                write!(f, "{code}: header field {field} has invalid value {value}")
            }
            Self::EmptyName { index } => {
                write!(f, "{code}: reference name {index} is empty")
            }
            Self::DuplicateName { name } => {
                write!(f, "{code}: duplicate reference name {name:?}")
            }
            Self::BinRange { ref_id, bin } => {
                write!(
                    f,
                    "{code}: reference {ref_id} bin {bin} is outside 0..={MAX_REGULAR_BIN}"
                )
            }
            Self::DuplicateBin { ref_id, bin } => {
                write!(f, "{code}: reference {ref_id} has duplicate bin {bin}")
            }
            Self::DuplicatePseudoBin { ref_id } => {
                write!(
                    f,
                    "{code}: reference {ref_id} has duplicate pseudo-bin {PSEUDO_BIN}"
                )
            }
            Self::ChunkOrder { ref_id, bin } => write!(
                f,
                "{code}: reference {ref_id} bin {bin} has a chunk whose begin is after its end"
            ),
            Self::PseudoBin { ref_id, n_chunk } => write!(
                f,
                "{code}: reference {ref_id} pseudo-bin {PSEUDO_BIN} is invalid (got {n_chunk} chunks)"
            ),
            Self::TrailingBytes { extra } => write!(f, "{code}: {extra} bytes follow the index"),
            Self::TooLarge { field } => write!(f, "{code}: {field} does not fit a 32-bit count"),
            Self::UnknownChrom { chrom } => write!(f, "{code}: no reference named {chrom:?}"),
            Self::BegOutOfRange { beg, max } => {
                write!(f, "{code}: begin {beg} is at or past the addressable limit {max}")
            }
        }
    }
}

impl std::error::Error for TbiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgzf(inner) => Some(inner),
            _ => None,
        }
    }
}

/// Bounds-checked little-endian reader over the decompressed payload.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Takes the next `n` bytes, or `Truncated` naming `field`.
    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], TbiError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(TbiError::Truncated { field })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(TbiError::Truncated { field })?;
        self.pos = end;
        Ok(slice)
    }

    /// Takes exactly `N` bytes as an array.
    fn array<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N], TbiError> {
        let slice = self.take(N, field)?;
        let mut buf = [0u8; N];
        buf.copy_from_slice(slice);
        Ok(buf)
    }

    fn read_i32(&mut self, field: &'static str) -> Result<i32, TbiError> {
        Ok(i32::from_le_bytes(self.array(field)?))
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, TbiError> {
        Ok(u32::from_le_bytes(self.array(field)?))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64, TbiError> {
        Ok(u64::from_le_bytes(self.array(field)?))
    }

    /// Reads a 32-bit count that must not be negative.
    fn read_count(&mut self, field: &'static str) -> Result<usize, TbiError> {
        let value = self.read_i32(field)?;
        usize::try_from(value).map_err(|_| TbiError::NegativeCount { field, value })
    }

    /// Bytes not yet consumed.
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

/// Reads a TBI index from its raw (BGZF-compressed) bytes.
///
/// # Errors
///
/// Returns [`TbiError::Bgzf`] when the input is not valid BGZF (including a missing EOF
/// block), [`TbiError::BadMagic`] when the magic bytes do not match `TBI\x01`,
/// [`TbiError::Truncated`] when any field runs past the end, [`TbiError::NegativeCount`]
/// for a negative count, [`TbiError::InvalidHeader`] for out-of-range header fields,
/// [`TbiError::NameCount`], [`TbiError::NameUnterminated`], [`TbiError::NameNotUtf8`],
/// [`TbiError::EmptyName`], and [`TbiError::DuplicateName`] for a malformed name table,
/// [`TbiError::ChunkOrder`], [`TbiError::BinRange`], [`TbiError::DuplicateBin`],
/// [`TbiError::PseudoBin`], and [`TbiError::DuplicatePseudoBin`] for malformed bins,
/// and [`TbiError::TrailingBytes`] for bytes after `n_no_coor`.
pub fn read_tbi(bytes: &[u8]) -> Result<Tbi, TbiError> {
    let payload = bgzf::decompress(bytes).map_err(TbiError::Bgzf)?;
    parse_payload(&payload)
}

/// Parses the decompressed TBI payload.
fn parse_payload(payload: &[u8]) -> Result<Tbi, TbiError> {
    let mut cur = Cursor {
        bytes: payload,
        pos: 0,
    };
    if cur.array::<4>("magic")? != MAGIC {
        return Err(TbiError::BadMagic);
    }
    let n_ref = cur.read_count("n_ref")?;
    let header = TbiHeader {
        format: cur.read_i32("format")?,
        col_seq: cur.read_i32("col_seq")?,
        col_beg: cur.read_i32("col_beg")?,
        col_end: cur.read_i32("col_end")?,
        meta: cur.read_i32("meta")?,
        skip: cur.read_i32("skip")?,
    };
    validate_header(header)?;
    let l_nm = cur.read_count("l_nm")?;
    let names = parse_names(cur.take(l_nm, "names")?, n_ref)?;
    let mut refs = Vec::new();
    for ref_id in 0..n_ref {
        refs.push(read_ref(&mut cur, ref_id)?);
    }
    let n_no_coor = read_trailer(&mut cur)?;
    Ok(Tbi {
        header,
        names,
        refs,
        n_no_coor,
    })
}

/// Splits the NUL-terminated name table into `n_ref` non-empty, unique UTF-8 names.
fn parse_names(mut block: &[u8], n_ref: usize) -> Result<Vec<String>, TbiError> {
    let mut names = Vec::new();
    let mut seen = BTreeSet::new();
    while !block.is_empty() {
        let nul = block
            .iter()
            .position(|&b| b == 0)
            .ok_or(TbiError::NameUnterminated)?;
        let (name, tail) = block.split_at(nul);
        let name = std::str::from_utf8(name).map_err(|_| TbiError::NameNotUtf8)?;
        if name.is_empty() {
            return Err(TbiError::EmptyName { index: names.len() });
        }
        if !seen.insert(name) {
            return Err(TbiError::DuplicateName {
                name: name.to_owned(),
            });
        }
        names.push(name.to_owned());
        block = &tail[1..];
    }
    if names.len() == n_ref {
        Ok(names)
    } else {
        Err(TbiError::NameCount {
            n_ref,
            n_names: names.len(),
        })
    }
}

/// Reads one reference's bins and linear index, refusing invalid or duplicate bins.
fn read_ref(cur: &mut Cursor<'_>, ref_id: usize) -> Result<TbiRefIndex, TbiError> {
    let n_bin = cur.read_count("n_bin")?;
    let mut bins = Vec::new();
    let mut seen_bins = BTreeSet::new();
    let mut metadata = None;
    for _ in 0..n_bin {
        read_bin_entry(cur, ref_id, &mut bins, &mut seen_bins, &mut metadata)?;
    }
    let n_intv = cur.read_count("n_intv")?;
    let mut intervals = Vec::new();
    for _ in 0..n_intv {
        intervals.push(VirtualOffset(cur.read_u64("ioffset")?));
    }
    Ok(TbiRefIndex {
        bins,
        intervals,
        metadata,
    })
}

/// Reads one bin entry (either pseudo-bin 37450 or a unique regular bin `0..=37448`).
fn read_bin_entry(
    cur: &mut Cursor<'_>,
    ref_id: usize,
    bins: &mut Vec<Bin>,
    seen_bins: &mut BTreeSet<u32>,
    metadata: &mut Option<RefMetadata>,
) -> Result<(), TbiError> {
    let id = cur.read_u32("bin")?;
    let n_chunk = cur.read_count("n_chunk")?;
    if id == PSEUDO_BIN {
        if metadata.is_some() {
            return Err(TbiError::DuplicatePseudoBin { ref_id });
        }
        if n_chunk != 2 {
            return Err(TbiError::PseudoBin { ref_id, n_chunk });
        }
        *metadata = Some(read_metadata(cur, ref_id)?);
        return Ok(());
    }
    if id > MAX_REGULAR_BIN {
        return Err(TbiError::BinRange { ref_id, bin: id });
    }
    if !seen_bins.insert(id) {
        return Err(TbiError::DuplicateBin { ref_id, bin: id });
    }
    let chunks = read_chunks(cur, ref_id, id, n_chunk)?;
    bins.push(Bin { id, chunks });
    Ok(())
}

/// Reads the body of pseudo-bin 37450: four `u64`s (`ref_beg <= ref_end`).
fn read_metadata(cur: &mut Cursor<'_>, ref_id: usize) -> Result<RefMetadata, TbiError> {
    let ref_beg = VirtualOffset(cur.read_u64("pseudo_bin")?);
    let ref_end = VirtualOffset(cur.read_u64("pseudo_bin")?);
    let n_mapped = cur.read_u64("pseudo_bin")?;
    let n_unmapped = cur.read_u64("pseudo_bin")?;
    if ref_beg > ref_end {
        return Err(TbiError::ChunkOrder {
            ref_id,
            bin: PSEUDO_BIN,
        });
    }
    Ok(RefMetadata {
        ref_beg,
        ref_end,
        n_mapped,
        n_unmapped,
    })
}

/// Reads `n` chunks of one bin, refusing any with begin after end.
fn read_chunks(
    cur: &mut Cursor<'_>,
    ref_id: usize,
    bin: u32,
    n: usize,
) -> Result<Vec<Chunk>, TbiError> {
    let mut chunks = Vec::new();
    for _ in 0..n {
        let begin = VirtualOffset(cur.read_u64("chunk_beg")?);
        let end = VirtualOffset(cur.read_u64("chunk_end")?);
        if begin > end {
            return Err(TbiError::ChunkOrder { ref_id, bin });
        }
        chunks.push(Chunk { begin, end });
    }
    Ok(chunks)
}

/// Reads the optional trailing `n_no_coor`: absent (`None`), exactly 8 bytes, or an error.
fn read_trailer(cur: &mut Cursor<'_>) -> Result<Option<u64>, TbiError> {
    match cur.remaining() {
        0 => Ok(None),
        1..=7 => Err(TbiError::Truncated { field: "n_no_coor" }),
        8 => {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&cur.bytes[cur.pos..cur.pos + 8]);
            cur.pos += 8;
            Ok(Some(u64::from_le_bytes(buf)))
        }
        extra => Err(TbiError::TrailingBytes { extra: extra - 8 }),
    }
}

/// Writes a TBI index as BGZF. The output is a pure function of `tbi`.
///
/// # Errors
///
/// Returns [`TbiError::InvalidHeader`] for out-of-range header fields,
/// [`TbiError::NameCount`] when the number of names differs from the number of
/// references, [`TbiError::EmptyName`], [`TbiError::NameNul`], or
/// [`TbiError::DuplicateName`] for invalid names, [`TbiError::TooLarge`] when a count
/// exceeds `i32::MAX`, [`TbiError::ChunkOrder`] for a chunk with begin after end,
/// [`TbiError::BinRange`] or [`TbiError::DuplicateBin`] for invalid regular bins, and
/// [`TbiError::PseudoBin`] when a regular bin carries id 37450.
pub fn write_tbi(tbi: &Tbi) -> Result<Vec<u8>, TbiError> {
    validate_header(tbi.header)?;
    if tbi.names.len() != tbi.refs.len() {
        return Err(TbiError::NameCount {
            n_ref: tbi.refs.len(),
            n_names: tbi.names.len(),
        });
    }
    let names = encode_names(&tbi.names)?;
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    put_count(&mut out, tbi.refs.len(), "n_ref")?;
    let h = tbi.header;
    for value in [h.format, h.col_seq, h.col_beg, h.col_end, h.meta, h.skip] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    put_count(&mut out, names.len(), "l_nm")?;
    out.extend_from_slice(&names);
    for (ref_id, index) in tbi.refs.iter().enumerate() {
        write_ref(&mut out, ref_id, index)?;
    }
    if let Some(n) = tbi.n_no_coor {
        out.extend_from_slice(&n.to_le_bytes());
    }
    Ok(bgzf::compress(&out))
}

/// Encodes the name table: each non-empty, unique name followed by a NUL.
fn encode_names(names: &[String]) -> Result<Vec<u8>, TbiError> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (index, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(TbiError::EmptyName { index });
        }
        if name.as_bytes().contains(&0) {
            return Err(TbiError::NameNul { index });
        }
        if !seen.insert(name.as_str()) {
            return Err(TbiError::DuplicateName { name: name.clone() });
        }
        out.extend_from_slice(name.as_bytes());
        out.push(0);
    }
    Ok(out)
}

/// Appends a 32-bit count, refusing values that do not fit.
fn put_count(out: &mut Vec<u8>, n: usize, field: &'static str) -> Result<(), TbiError> {
    let value = i32::try_from(n).map_err(|_| TbiError::TooLarge { field })?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Appends one reference: regular bins, pseudo-bin, then the linear index.
fn write_ref(out: &mut Vec<u8>, ref_id: usize, index: &TbiRefIndex) -> Result<(), TbiError> {
    let n_bin = index.bins.len() + usize::from(index.metadata.is_some());
    put_count(out, n_bin, "n_bin")?;
    let mut seen_bins = BTreeSet::new();
    for bin in &index.bins {
        if bin.id != PSEUDO_BIN && bin.id <= MAX_REGULAR_BIN && !seen_bins.insert(bin.id) {
            return Err(TbiError::DuplicateBin {
                ref_id,
                bin: bin.id,
            });
        }
        write_bin(out, ref_id, bin)?;
    }
    if let Some(m) = index.metadata {
        if m.ref_beg > m.ref_end {
            return Err(TbiError::ChunkOrder {
                ref_id,
                bin: PSEUDO_BIN,
            });
        }
        out.extend_from_slice(&PSEUDO_BIN.to_le_bytes());
        out.extend_from_slice(&2_i32.to_le_bytes());
        for value in [m.ref_beg.0, m.ref_end.0, m.n_mapped, m.n_unmapped] {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    put_count(out, index.intervals.len(), "n_intv")?;
    for offset in &index.intervals {
        out.extend_from_slice(&offset.0.to_le_bytes());
    }
    Ok(())
}

/// Appends one regular bin and its chunks.
fn write_bin(out: &mut Vec<u8>, ref_id: usize, bin: &Bin) -> Result<(), TbiError> {
    if bin.id == PSEUDO_BIN {
        return Err(TbiError::PseudoBin {
            ref_id,
            n_chunk: bin.chunks.len(),
        });
    }
    if bin.id > MAX_REGULAR_BIN {
        return Err(TbiError::BinRange {
            ref_id,
            bin: bin.id,
        });
    }
    out.extend_from_slice(&bin.id.to_le_bytes());
    put_count(out, bin.chunks.len(), "n_chunk")?;
    for chunk in &bin.chunks {
        if chunk.begin > chunk.end {
            return Err(TbiError::ChunkOrder {
                ref_id,
                bin: bin.id,
            });
        }
        out.extend_from_slice(&chunk.begin.0.to_le_bytes());
        out.extend_from_slice(&chunk.end.0.to_le_bytes());
    }
    Ok(())
}

/// The error for a name that is not a reference of the index.
fn unknown_chrom(chrom: &str) -> TbiError {
    TbiError::UnknownChrom {
        chrom: chrom.to_owned(),
    }
}

impl Tbi {
    /// The chunks that may hold lines overlapping `[beg, end)` on sequence `chrom`.
    ///
    /// `beg` and `end` are 0-based, half-open. Bins come from `reg2bins`; chunks ending
    /// at or before the linear-index floor are dropped; the rest are sorted and merged
    /// where they overlap or touch. An empty region (`beg >= end`) yields no chunks.
    ///
    /// # Errors
    ///
    /// Returns [`TbiError::UnknownChrom`] when no reference is named `chrom`, and
    /// [`TbiError::BegOutOfRange`] when `beg` is at or past `2^29`.
    pub fn query_chunks(&self, chrom: &str, beg: u32, end: u32) -> Result<Vec<Chunk>, TbiError> {
        let ref_id = self
            .names
            .iter()
            .position(|name| name.as_str() == chrom)
            .ok_or_else(|| unknown_chrom(chrom))?;
        let index = self.refs.get(ref_id).ok_or_else(|| unknown_chrom(chrom))?;
        let max = crate::bai::MAX_REGION_END;
        if beg >= max {
            return Err(TbiError::BegOutOfRange { beg, max });
        }
        if beg >= end {
            return Ok(Vec::new());
        }
        let floor = min_offset(&index.intervals, beg);
        let wanted = reg2bins(beg, end);
        let chunks: Vec<Chunk> = index
            .bins
            .iter()
            .filter(|bin| wanted.binary_search(&bin.id).is_ok())
            .flat_map(|bin| bin.chunks.iter().copied())
            .filter(|chunk| chunk.end > floor)
            .collect();
        Ok(merge_chunks(chunks))
    }
}

/// Round-trip, region-query, and refusal tests.
#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn ok<T, E: fmt::Debug>(r: Result<T, E>) -> T {
        r.expect("expected Ok")
    }

    #[track_caller]
    fn err<T: fmt::Debug, E>(r: Result<T, E>) -> E {
        r.expect_err("expected Err")
    }

    fn vo(v: u64) -> VirtualOffset {
        VirtualOffset(v)
    }

    fn chunk(begin: u64, end: u64) -> Chunk {
        Chunk {
            begin: vo(begin),
            end: vo(end),
        }
    }

    #[test]
    fn query_refuses_begin_at_or_past_the_addressable_limit() {
        let tbi = query_fixture();
        let max = crate::bai::MAX_REGION_END;
        assert_eq!(
            err(tbi.query_chunks("chr1", max, max + 100)),
            TbiError::BegOutOfRange { beg: max, max }
        );
        assert_eq!(
            err(tbi.query_chunks("chr3", u32::MAX, u32::MAX)),
            TbiError::BegOutOfRange { beg: u32::MAX, max }
        );
        assert!(tbi.query_chunks("chr1", max - 1, max).is_ok());
    }

    fn bin(id: u32, chunks: Vec<Chunk>) -> Bin {
        Bin { id, chunks }
    }

    fn le32(v: i32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    fn le64(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    /// Magic, `n_ref`, the six header fields of a VCF index, then `l_nm` and `names`.
    fn prefix(n_ref: i32, names: &[u8]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(le32(n_ref));
        for field in [2, 1, 2, 0, 35, 0] {
            out.extend(le32(field));
        }
        out.extend(le32(i32::try_from(names.len()).unwrap_or(i32::MAX)));
        out.extend_from_slice(names);
        out
    }

    fn vcf_header() -> TbiHeader {
        TbiHeader {
            format: 2,
            col_seq: 1,
            col_beg: 2,
            col_end: 0,
            meta: i32::from(b'#'),
            skip: 0,
        }
    }

    /// Three references: `chr1` has two windows of linear index, `chr2` is empty, `chr3`
    /// has one chunk in bin 4681 and a pseudo-bin.
    fn sample_tbi() -> Tbi {
        Tbi {
            header: vcf_header(),
            names: vec!["chr1".into(), "chr2".into(), "chr3".into()],
            refs: vec![
                TbiRefIndex {
                    bins: vec![
                        bin(0, vec![chunk(0x10, 0x20)]),
                        bin(4681, vec![chunk(0x20, 0x90), chunk(0xA0, 0xB0)]),
                    ],
                    intervals: vec![vo(0x10), vo(0x50)],
                    metadata: Some(RefMetadata {
                        ref_beg: vo(0x10),
                        ref_end: vo(0xB0),
                        n_mapped: 12,
                        n_unmapped: 3,
                    }),
                },
                TbiRefIndex {
                    bins: Vec::new(),
                    intervals: Vec::new(),
                    metadata: None,
                },
                TbiRefIndex {
                    bins: vec![bin(4681, vec![chunk(0x100, 0x200)])],
                    intervals: vec![vo(0x100)],
                    metadata: Some(RefMetadata {
                        ref_beg: vo(0x100),
                        ref_end: vo(0x200),
                        n_mapped: 1,
                        n_unmapped: 0,
                    }),
                },
            ],
            n_no_coor: Some(7),
        }
    }

    /// Three references, with bin and window layouts chosen for the query tests.
    fn query_fixture() -> Tbi {
        Tbi {
            header: vcf_header(),
            names: vec!["chr1".into(), "chr2".into(), "chr3".into()],
            refs: vec![
                TbiRefIndex {
                    bins: vec![
                        bin(0, vec![chunk(0x300, 0x400)]),
                        bin(4681, vec![chunk(0x10, 0x50), chunk(0x80, 0x180)]),
                        bin(4682, vec![chunk(0x500, 0x600)]),
                    ],
                    intervals: vec![vo(0x100), vo(0x200)],
                    metadata: None,
                },
                TbiRefIndex {
                    bins: vec![bin(
                        0,
                        vec![
                            chunk(0x1000, 0x1100),
                            chunk(0x1080, 0x1200),
                            chunk(0x1200, 0x1300),
                            chunk(0x2000, 0x2100),
                        ],
                    )],
                    intervals: Vec::new(),
                    metadata: None,
                },
                TbiRefIndex {
                    bins: vec![bin(4681, vec![chunk(0x10, 0x20)])],
                    intervals: Vec::new(),
                    metadata: None,
                },
            ],
            n_no_coor: None,
        }
    }

    #[test]
    fn empty_index_round_trips() {
        let tbi = Tbi {
            header: vcf_header(),
            names: Vec::new(),
            refs: Vec::new(),
            n_no_coor: None,
        };
        let bytes = ok(write_tbi(&tbi));
        assert_eq!(ok(read_tbi(&bytes)), tbi);
        assert_eq!(ok(bgzf::decompress(&bytes)), prefix(0, b""));
    }

    #[test]
    fn multi_chrom_vcf_round_trips_with_pseudo_bin_and_no_coor() {
        let tbi = sample_tbi();
        let bytes = ok(write_tbi(&tbi));
        let back = ok(read_tbi(&bytes));
        assert_eq!(back, tbi);
        assert_eq!(back.refs[0].metadata, tbi.refs[0].metadata);
        assert_eq!(back.n_no_coor, Some(7));
        let payload = ok(bgzf::decompress(&bytes));
        assert!(payload.starts_with(b"TBI\x01"));
    }

    #[test]
    fn sam_bed_and_generic_headers_round_trip() {
        for format in [1, 0x10000, 0] {
            let mut tbi = sample_tbi();
            tbi.header = TbiHeader {
                format,
                col_seq: 3,
                col_beg: 4,
                col_end: 5,
                meta: 0,
                skip: 1,
            };
            let back = ok(read_tbi(&ok(write_tbi(&tbi))));
            assert_eq!(back, tbi);
            assert_eq!(back.header.kind(), format & 0xFFFF);
            assert_eq!(back.header.zero_based(), (format & 0x10000) != 0);
        }
    }

    #[test]
    fn absent_no_coor_round_trips_as_none() {
        let mut tbi = sample_tbi();
        tbi.n_no_coor = None;
        assert_eq!(ok(read_tbi(&ok(write_tbi(&tbi)))).n_no_coor, None);
    }

    #[test]
    fn query_by_name_prunes_by_linear_index() {
        let tbi = query_fixture();
        // Window 0 floor is 0x100: the (0x10, 0x50) chunk ends before it and is pruned.
        assert_eq!(
            ok(tbi.query_chunks("chr1", 0, 100)),
            vec![chunk(0x80, 0x180), chunk(0x300, 0x400)]
        );
        // Window 1 floor is 0x200: bin 4682 is reached and the bin-0 chunk survives.
        assert_eq!(
            ok(tbi.query_chunks("chr1", 16_384, 16_400)),
            vec![chunk(0x300, 0x400), chunk(0x500, 0x600)]
        );
    }

    #[test]
    fn query_merges_overlapping_and_touching_chunks() {
        let tbi = query_fixture();
        assert_eq!(
            ok(tbi.query_chunks("chr2", 0, 10)),
            vec![chunk(0x1000, 0x1300), chunk(0x2000, 0x2100)]
        );
    }

    #[test]
    fn empty_region_yields_no_chunks() {
        let tbi = query_fixture();
        assert!(ok(tbi.query_chunks("chr1", 50, 50)).is_empty());
        assert!(ok(tbi.query_chunks("chr1", 60, 10)).is_empty());
    }

    #[test]
    fn region_outside_every_bin_yields_nothing() {
        let tbi = query_fixture();
        // chr3's only bin is 4681 (covers [0, 16384)); [20000, 20010) lies in bin 4682.
        assert!(ok(tbi.query_chunks("chr3", 20_000, 20_010)).is_empty());
    }

    #[test]
    fn unknown_chrom_is_refused() {
        let tbi = query_fixture();
        assert_eq!(
            err(tbi.query_chunks("chrZ", 0, 10)),
            TbiError::UnknownChrom {
                chrom: "chrZ".into()
            }
        );
        // Refused even when the region is empty.
        assert!(matches!(
            err(tbi.query_chunks("chrZ", 5, 5)),
            TbiError::UnknownChrom { .. }
        ));
    }

    #[test]
    fn non_bgzf_input_is_refused() {
        assert!(matches!(err(read_tbi(&prefix(0, b""))), TbiError::Bgzf(_)));
        assert!(matches!(err(read_tbi(b"")), TbiError::Bgzf(_)));
    }

    #[test]
    fn missing_eof_block_is_refused() {
        let bytes = bgzf::compress(&prefix(0, b""));
        let cut = &bytes[..bytes.len() - bgzf::EOF_BLOCK.len()];
        assert!(matches!(err(read_tbi(cut)), TbiError::Bgzf(_)));
    }

    #[test]
    fn bad_and_truncated_magic_are_refused() {
        assert_eq!(
            err(read_tbi(&bgzf::compress(b"BAI\x01\0\0\0\0"))),
            TbiError::BadMagic
        );
        assert_eq!(
            err(read_tbi(&bgzf::compress(b"TB"))),
            TbiError::Truncated { field: "magic" }
        );
    }

    #[test]
    fn truncated_header_field_is_refused() {
        let payload = [MAGIC.to_vec(), le32(0)].concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&payload))),
            TbiError::Truncated { field: "format" }
        );
    }

    #[test]
    fn negative_counts_are_refused() {
        let neg_nref = [MAGIC.to_vec(), le32(-1)].concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&neg_nref))),
            TbiError::NegativeCount {
                field: "n_ref",
                value: -1
            }
        );
        let mut neg_lnm = prefix(0, b"");
        let at = neg_lnm.len() - 4;
        neg_lnm[at..].copy_from_slice(&le32(-5));
        assert_eq!(
            err(read_tbi(&bgzf::compress(&neg_lnm))),
            TbiError::NegativeCount {
                field: "l_nm",
                value: -5
            }
        );
        let neg_nbin = [prefix(1, b"chr1\0"), le32(-1)].concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&neg_nbin))),
            TbiError::NegativeCount {
                field: "n_bin",
                value: -1
            }
        );
    }

    #[test]
    fn name_table_mismatches_are_refused() {
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(2, b"chr1\0")))),
            TbiError::NameCount {
                n_ref: 2,
                n_names: 1
            }
        );
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(1, b"chr1")))),
            TbiError::NameUnterminated
        );
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(1, &[0xff, 0])))),
            TbiError::NameNotUtf8
        );
    }

    #[test]
    fn chunk_order_and_pseudo_bin_are_refused() {
        let order = [
            prefix(1, b"chr1\0"),
            [
                le32(1),
                le32(4681),
                le32(1),
                le64(0x20),
                le64(0x10),
                le32(0),
            ]
            .concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&order))),
            TbiError::ChunkOrder {
                ref_id: 0,
                bin: 4681
            }
        );
        let pseudo = [
            prefix(1, b"chr1\0"),
            [le32(1), le32(37_450), le32(1)].concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&pseudo))),
            TbiError::PseudoBin {
                ref_id: 0,
                n_chunk: 1
            }
        );
    }

    #[test]
    fn truncated_chunk_is_refused() {
        let cut = [
            prefix(1, b"chr1\0"),
            [le32(1), le32(4681), le32(1), le64(0x10)].concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&cut))),
            TbiError::Truncated { field: "chunk_end" }
        );
    }

    #[test]
    fn trailer_lengths_are_checked() {
        let base = prefix(0, b"");
        let short = [base.clone(), vec![0; 3]].concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&short))),
            TbiError::Truncated { field: "n_no_coor" }
        );
        let long = [base, vec![0; 11]].concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&long))),
            TbiError::TrailingBytes { extra: 3 }
        );
    }

    #[test]
    fn writer_refuses_inconsistent_input() {
        let mut short_names = sample_tbi();
        short_names.names.pop();
        assert_eq!(
            err(write_tbi(&short_names)),
            TbiError::NameCount {
                n_ref: 3,
                n_names: 2
            }
        );

        let mut nul_name = sample_tbi();
        nul_name.names[0] = "ch\0r1".to_owned();
        assert_eq!(err(write_tbi(&nul_name)), TbiError::NameNul { index: 0 });

        let mut pseudo_in_bins = sample_tbi();
        pseudo_in_bins.refs[1]
            .bins
            .push(bin(37_450, vec![chunk(0, 0)]));
        assert_eq!(
            err(write_tbi(&pseudo_in_bins)),
            TbiError::PseudoBin {
                ref_id: 1,
                n_chunk: 1
            }
        );

        let mut reversed = sample_tbi();
        reversed.refs[2].bins[0].chunks.push(chunk(5, 1));
        assert_eq!(
            err(write_tbi(&reversed)),
            TbiError::ChunkOrder {
                ref_id: 2,
                bin: 4681
            }
        );

        let mut out = Vec::new();
        assert_eq!(
            err(put_count(&mut out, usize::MAX, "n_ref")),
            TbiError::TooLarge { field: "n_ref" }
        );
    }

    #[test]
    fn error_codes_and_display_cover_all_variants() {
        use std::error::Error as _;

        let bgzf_err = bgzf::decompress(b"not-bgzf").expect_err("bad bgzf");
        let cases: Vec<(TbiError, &'static str, bool)> = vec![
            (TbiError::BadMagic, "BIO_ERR_TBI_MAGIC", false),
            (TbiError::Bgzf(bgzf_err), "BIO_ERR_TBI_BGZF", true),
            (
                TbiError::Truncated { field: "n_bin" },
                "BIO_ERR_TBI_TRUNCATED",
                false,
            ),
            (
                TbiError::NegativeCount {
                    field: "n_ref",
                    value: -1,
                },
                "BIO_ERR_TBI_NEGATIVE_COUNT",
                false,
            ),
            (
                TbiError::NameCount {
                    n_ref: 2,
                    n_names: 1,
                },
                "BIO_ERR_TBI_NAME_COUNT",
                false,
            ),
            (
                TbiError::NameUnterminated,
                "BIO_ERR_TBI_NAME_UNTERMINATED",
                false,
            ),
            (TbiError::NameNotUtf8, "BIO_ERR_TBI_NAME_UTF8", false),
            (
                TbiError::NameNul { index: 0 },
                "BIO_ERR_TBI_NAME_NUL",
                false,
            ),
            (
                TbiError::InvalidHeader {
                    field: "format",
                    value: 99,
                },
                "BIO_ERR_TBI_HEADER",
                false,
            ),
            (
                TbiError::EmptyName { index: 0 },
                "BIO_ERR_TBI_EMPTY_NAME",
                false,
            ),
            (
                TbiError::DuplicateName {
                    name: "chr1".into(),
                },
                "BIO_ERR_TBI_DUPLICATE_NAME",
                false,
            ),
            (
                TbiError::BinRange {
                    ref_id: 0,
                    bin: 37_449,
                },
                "BIO_ERR_TBI_BIN_RANGE",
                false,
            ),
            (
                TbiError::DuplicateBin { ref_id: 0, bin: 0 },
                "BIO_ERR_TBI_DUPLICATE_BIN",
                false,
            ),
            (
                TbiError::DuplicatePseudoBin { ref_id: 0 },
                "BIO_ERR_TBI_DUPLICATE_PSEUDO_BIN",
                false,
            ),
            (
                TbiError::ChunkOrder { ref_id: 0, bin: 1 },
                "BIO_ERR_TBI_CHUNK_ORDER",
                false,
            ),
            (
                TbiError::PseudoBin {
                    ref_id: 0,
                    n_chunk: 1,
                },
                "BIO_ERR_TBI_PSEUDO_BIN",
                false,
            ),
            (
                TbiError::TrailingBytes { extra: 4 },
                "BIO_ERR_TBI_TRAILING_BYTES",
                false,
            ),
            (
                TbiError::TooLarge { field: "n_bin" },
                "BIO_ERR_TBI_TOO_LARGE",
                false,
            ),
            (
                TbiError::UnknownChrom {
                    chrom: "chrX".into(),
                },
                "BIO_ERR_TBI_UNKNOWN_CHROM",
                false,
            ),
            (
                TbiError::BegOutOfRange {
                    beg: 1 << 29,
                    max: 1 << 29,
                },
                "BIO_ERR_TBI_BEG_RANGE",
                false,
            ),
        ];

        for (e, code, has_source) in cases {
            assert_eq!(e.code(), code);
            let msg = e.to_string();
            assert!(msg.starts_with(code), "display missing code: {msg}");
            assert_eq!(
                e.source().is_some(),
                has_source,
                "source mismatch for {code}"
            );
        }
    }

    #[test]
    fn cursor_take_checked_add_overflow_is_refused() {
        let mut cur = Cursor {
            bytes: &[1, 2, 3, 4],
            pos: 2,
        };
        assert_eq!(
            err(cur.take(usize::MAX, "overflow")),
            TbiError::Truncated { field: "overflow" }
        );
    }

    #[test]
    fn truncated_pseudo_bin_body_is_refused_at_every_field() {
        for body_len in [0_usize, 8, 16, 24] {
            let cut = [
                prefix(1, b"chr1\0"),
                [le32(1), le32(PSEUDO_BIN as i32), le32(2)].concat(),
                vec![0_u8; body_len],
            ]
            .concat();
            assert_eq!(
                err(read_tbi(&bgzf::compress(&cut))),
                TbiError::Truncated {
                    field: "pseudo_bin"
                }
            );
        }
    }

    #[test]
    fn pseudo_bin_with_ref_beg_after_ref_end_is_refused_on_read_and_write() {
        let bad_read = [
            prefix(1, b"chr1\0"),
            [
                le32(1),
                le32(PSEUDO_BIN as i32),
                le32(2),
                le64(0x200),
                le64(0x100),
                le64(1),
                le64(0),
                le32(0),
            ]
            .concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&bad_read))),
            TbiError::ChunkOrder {
                ref_id: 0,
                bin: PSEUDO_BIN
            }
        );

        let mut bad_write = sample_tbi();
        bad_write.refs[0].metadata = Some(RefMetadata {
            ref_beg: vo(0x200),
            ref_end: vo(0x100),
            n_mapped: 1,
            n_unmapped: 0,
        });
        assert_eq!(
            err(write_tbi(&bad_write)),
            TbiError::ChunkOrder {
                ref_id: 0,
                bin: PSEUDO_BIN
            }
        );
    }

    #[test]
    fn query_handles_mismatched_refs_and_non_matching_bins() {
        let tbi = Tbi {
            header: TbiHeader {
                format: 2,
                col_seq: 1,
                col_beg: 2,
                col_end: 0,
                meta: i32::from(b'#'),
                skip: 0,
            },
            names: vec!["chr1".into(), "chr2".into()],
            refs: vec![TbiRefIndex {
                bins: vec![
                    bin(4681, vec![chunk(0x100, 0x200)]),
                    bin(4685, vec![chunk(0x300, 0x400)]),
                ],
                intervals: vec![vo(0x50)],
                metadata: None,
            }],
            n_no_coor: None,
        };
        assert_eq!(
            ok(tbi.query_chunks("chr1", 0, 16_384)),
            vec![chunk(0x100, 0x200)]
        );
        assert_eq!(
            err(tbi.query_chunks("chr2", 0, 100)),
            TbiError::UnknownChrom {
                chrom: "chr2".into()
            }
        );
    }

    #[test]
    fn reg2bins_is_strictly_ascending_for_binary_search() {
        for (beg, end) in [
            (0, 1),
            (0, 16_384),
            (16_383, 16_385),
            (1_000, 5_000_000),
            (0, 1 << 29),
        ] {
            let bins = reg2bins(beg, end);
            assert!(
                bins.windows(2).all(|w| w[0] < w[1]),
                "reg2bins({beg}, {end}) not strictly ascending"
            );
        }
    }

    #[test]
    fn header_validation_refuses_invalid_fields_on_read_and_write() {
        let bad_headers: [(TbiHeader, &'static str, i32); 9] = [
            (
                TbiHeader {
                    format: 3,
                    ..vcf_header()
                },
                "format",
                3,
            ),
            (
                TbiHeader {
                    format: 0xFFFF,
                    ..vcf_header()
                },
                "format",
                0xFFFF,
            ),
            (
                TbiHeader {
                    format: 0x20000,
                    ..vcf_header()
                },
                "format",
                0x20000,
            ),
            (
                TbiHeader {
                    col_seq: 0,
                    ..vcf_header()
                },
                "col_seq",
                0,
            ),
            (
                TbiHeader {
                    col_beg: 0,
                    ..vcf_header()
                },
                "col_beg",
                0,
            ),
            (
                TbiHeader {
                    col_end: -1,
                    ..vcf_header()
                },
                "col_end",
                -1,
            ),
            (
                TbiHeader {
                    meta: -1,
                    ..vcf_header()
                },
                "meta",
                -1,
            ),
            (
                TbiHeader {
                    meta: 256,
                    ..vcf_header()
                },
                "meta",
                256,
            ),
            (
                TbiHeader {
                    skip: -1,
                    ..vcf_header()
                },
                "skip",
                -1,
            ),
        ];
        for (hdr, field, value) in bad_headers {
            let mut tbi = sample_tbi();
            tbi.header = hdr;
            assert_eq!(
                err(write_tbi(&tbi)),
                TbiError::InvalidHeader { field, value }
            );
            let mut raw = MAGIC.to_vec();
            raw.extend(le32(0));
            for v in [
                hdr.format,
                hdr.col_seq,
                hdr.col_beg,
                hdr.col_end,
                hdr.meta,
                hdr.skip,
            ] {
                raw.extend(le32(v));
            }
            raw.extend(le32(0));
            assert_eq!(
                err(read_tbi(&bgzf::compress(&raw))),
                TbiError::InvalidHeader { field, value }
            );
        }
    }

    #[test]
    fn duplicate_and_empty_names_and_bad_or_duplicate_bins_are_refused() {
        // Reader: empty name (leading NUL and consecutive NULs) and duplicate name.
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(1, b"\0")))),
            TbiError::EmptyName { index: 0 }
        );
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(2, b"chr1\0\0")))),
            TbiError::EmptyName { index: 1 }
        );
        assert_eq!(
            err(read_tbi(&bgzf::compress(&prefix(2, b"chr1\0chr1\0")))),
            TbiError::DuplicateName {
                name: "chr1".into()
            }
        );

        // Writer: empty name and duplicate name.
        let mut empty_name = sample_tbi();
        empty_name.names[1] = String::new();
        assert_eq!(
            err(write_tbi(&empty_name)),
            TbiError::EmptyName { index: 1 }
        );

        let mut dup_name = sample_tbi();
        dup_name.names[2] = "chr1".into();
        assert_eq!(
            err(write_tbi(&dup_name)),
            TbiError::DuplicateName {
                name: "chr1".into()
            }
        );

        // Reader: out-of-range bin (37_449), duplicate regular bin, duplicate pseudo-bin.
        let bad_bin = [
            prefix(1, b"chr1\0"),
            [le32(1), le32(37_449), le32(0), le32(0)].concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&bad_bin))),
            TbiError::BinRange {
                ref_id: 0,
                bin: 37_449
            }
        );
        let dup_bin = [
            prefix(1, b"chr1\0"),
            [le32(2), le32(4681), le32(0), le32(4681), le32(0), le32(0)].concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&dup_bin))),
            TbiError::DuplicateBin {
                ref_id: 0,
                bin: 4681
            }
        );
        let dup_pseudo = [
            prefix(1, b"chr1\0"),
            [
                le32(2),
                le32(PSEUDO_BIN as i32),
                le32(2),
                le64(0x10),
                le64(0x20),
                le64(1),
                le64(0),
                le32(PSEUDO_BIN as i32),
                le32(2),
                le64(0x10),
                le64(0x20),
                le64(1),
                le64(0),
                le32(0),
            ]
            .concat(),
        ]
        .concat();
        assert_eq!(
            err(read_tbi(&bgzf::compress(&dup_pseudo))),
            TbiError::DuplicatePseudoBin { ref_id: 0 }
        );

        // Writer: out-of-range bin (37_449) and duplicate regular bin.
        let mut bad_wbin = sample_tbi();
        bad_wbin.refs[1].bins.push(bin(37_449, Vec::new()));
        assert_eq!(
            err(write_tbi(&bad_wbin)),
            TbiError::BinRange {
                ref_id: 1,
                bin: 37_449
            }
        );
        let mut dup_wbin = sample_tbi();
        dup_wbin.refs[0].bins.push(bin(4681, Vec::new()));
        assert_eq!(
            err(write_tbi(&dup_wbin)),
            TbiError::DuplicateBin {
                ref_id: 0,
                bin: 4681
            }
        );
    }

    proptest::proptest! {
        #[test]
        fn read_tbi_never_panics_on_arbitrary_and_structured_bytes(tail in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..256)) {
            let _ = read_tbi(&tail);
            let mut framed = Vec::with_capacity(4 + tail.len());
            framed.extend_from_slice(&MAGIC);
            framed.extend_from_slice(&tail);
            let _ = read_tbi(&bgzf::compress(&framed));
        }
    }
}
