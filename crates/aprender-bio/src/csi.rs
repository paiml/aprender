//! CSI v1 index read, deterministic write, and region query (`BIO-CSI-001`).
//!
//! A CSI index generalises the BAI binning scheme to any coordinate-sorted format
//! whose records are BGZF-compressed. The index is itself a BGZF stream whose payload
//! carries `min_shift` (log2 of the leaf bin size), `depth` (bin levels below the
//! root), an opaque auxiliary header, and per reference a list of bins. Each bin
//! holds an `loffset` (the lowest virtual file offset of any record overlapping that
//! bin per CSIv1 §2, not merely records stored in that bin) and the chunks that hold
//! the records assigned to that bin.
//!
//! A depth `d` index has bin ids `0..bin_limit(d)`, where `bin_limit(d)` is the total
//! number of bins `(8^(d+1) - 1) / 7`. The pseudo-bin, which carries [`RefMetadata`],
//! is `bin_limit(d) + 1` (37,450 at depth 5, matching BAI).
//!
//! [`read_csi`] refuses any layout it cannot account for, by error code. [`write_csi`]
//! is a pure function of its input, and reading its output gives back the same [`Csi`]
//! (except that the pseudo-bin's `loffset` is not represented and is always written as
//! zero). [`Csi::query_chunks`] answers "which chunks may hold records overlapping
//! `[beg, end)`" by computing the query's `min_off` from the deepest present bin along
//! the leaf-to-root ancestor chain covering `beg` (matching htslib `hts_itr_query`),
//! pruning chunks with `end <= min_off`, and sorting and merging the rest.
//!
//! [`read_csi`] decompresses the BGZF stream first; once decompressed, nothing here
//! allocates on untrusted index counts beyond what the payload actually holds: every
//! count is followed by that many reads, and a short read is `Truncated`.

use std::collections::BTreeSet;
use std::fmt;

use crate::bai::{merge_chunks, Chunk, RefMetadata, VirtualOffset};
use crate::bgzf::{self, BgzfError};

/// `CSI\1`.
const MAGIC: [u8; 4] = *b"CSI\x01";
/// Largest `min_shift + 3 * depth`, so every bin limit and offset fits in `u64`.
const MAX_SPAN: u32 = 62;

/// The largest number of bins a depth-`depth` index can name: `((1 << (3 * depth + 3)) - 1) / 7`.
///
/// Regular bin ids are `0..bin_limit(depth)`. Depths whose bit count overflows `u64`
/// yield 0; no valid index has such a depth, and `validate_geometry` refuses it first.
#[must_use]
pub fn bin_limit(depth: u8) -> u32 {
    let slots = 1_u64.checked_shl(3 * u32::from(depth) + 3).unwrap_or(0);
    u32::try_from(slots.saturating_sub(1) / 7).unwrap_or(u32::MAX)
}

/// The pseudo-bin id that carries [`RefMetadata`]: `bin_limit(depth) + 1`
/// (37,450 at depth 5).
#[must_use]
pub fn pseudo_bin(depth: u8) -> u32 {
    bin_limit(depth).saturating_add(1)
}

/// First bin id of level `level` (0 is the root): `(8^level - 1) / 7`.
fn level_base(level: u32) -> u64 {
    ((1_u64 << (3 * level)) - 1) / 7
}

/// Refuses a geometry outside `min_shift` in `1..=59`, `depth` in `1..=10`, and
/// `min_shift + 3 * depth <= 62`.
fn validate_geometry(min_shift: u8, depth: u8) -> Result<(), CsiError> {
    if !(1..=59).contains(&min_shift) {
        return Err(CsiError::MinShift {
            value: i32::from(min_shift),
        });
    }
    if !(1..=10).contains(&depth) {
        return Err(CsiError::Depth {
            value: i32::from(depth),
        });
    }
    if u32::from(min_shift) + 3 * u32::from(depth) > MAX_SPAN {
        return Err(CsiError::Span { min_shift, depth });
    }
    Ok(())
}

/// Converts the on-disk `i32` geometry to `u8`s, then validates it.
fn geometry_from_disk(min_shift: i32, depth: i32) -> Result<(u8, u8), CsiError> {
    let shift = u8::try_from(min_shift).map_err(|_| CsiError::MinShift { value: min_shift })?;
    let levels = u8::try_from(depth).map_err(|_| CsiError::Depth { value: depth })?;
    validate_geometry(shift, levels)?;
    Ok((shift, levels))
}

/// Bin ids are below `bin_limit(depth) <= 2^31`, so the saturation is unreachable.
fn bin_id(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// The bins that may hold records overlapping `[beg, end)` (CSI generalised `reg2bins`).
///
/// Returns the ids in ascending order, one run per level from the root down. An empty
/// range (`beg >= end`) or an invalid geometry yields no bins. `end` is clamped to the
/// index span `2^(min_shift + 3 * depth)`.
#[must_use]
pub fn reg2bins(beg: u64, end: u64, min_shift: u8, depth: u8) -> Vec<u32> {
    if beg >= end || validate_geometry(min_shift, depth).is_err() {
        return Vec::new();
    }
    let top = u32::from(min_shift) + 3 * u32::from(depth);
    let span = 1_u64 << top;
    if beg >= span {
        return Vec::new();
    }
    let last = end.min(span) - 1;
    let mut bins = Vec::new();
    for level in 0..=u32::from(depth) {
        let shift = top - 3 * level;
        let base = level_base(level);
        let first = base + (beg >> shift);
        let final_bin = base + (last >> shift);
        bins.extend((first..=final_bin).map(bin_id));
    }
    bins
}

/// Whether bin `id` covers at least one base of `[beg, end)`: the same test as
/// [`reg2bins`], applied to one bin without enumerating the region's bins.
fn bin_overlaps(id: u32, beg: u64, end: u64, min_shift: u8, depth: u8) -> bool {
    let top = u32::from(min_shift) + 3 * u32::from(depth);
    let id = u64::from(id);
    (0..=u32::from(depth)).any(|level| {
        let base = level_base(level);
        let count = 1_u64 << (3 * level);
        if id < base || id - base >= count {
            return false;
        }
        let shift = top - 3 * level;
        let start = (id - base) << shift;
        start < end && beg < start + (1_u64 << shift)
    })
}

/// Computes the query-level minimum virtual offset for `[beg, ..)` matching htslib
/// `hts_itr_query` (CSIv1 §2): walks from the leaf bin covering `beg` upward to the
/// root and returns the `loffset` of the first (deepest) bin present in `bins`, or
/// `VirtualOffset(0)` if no ancestor bin is present.
fn min_offset_for_beg(bins: &[CsiBin], beg: u64, min_shift: u8, depth: u8) -> VirtualOffset {
    let top = u32::from(min_shift) + 3 * u32::from(depth);
    for level in (0..=u32::from(depth)).rev() {
        let shift = top - 3 * level;
        let ancestor = bin_id(level_base(level) + (beg >> shift));
        if let Some(bin) = bins.iter().find(|b| b.id == ancestor) {
            return bin.loffset;
        }
    }
    VirtualOffset(0)
}

/// One bin of a reference: its id, its `loffset`, and the chunks that hold its records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsiBin {
    /// The bin id, in `0..bin_limit(depth)`.
    pub id: u32,
    /// The lowest virtual file offset of any record overlapping this bin (CSIv1 §2).
    pub loffset: VirtualOffset,
    /// The chunks in the order they are stored.
    pub chunks: Vec<Chunk>,
}

/// The index of one reference sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsiRefIndex {
    /// The regular bins, in stored order (pseudo-bin excluded).
    pub bins: Vec<CsiBin>,
    /// The pseudo-bin statistics, when the index carries them.
    pub metadata: Option<RefMetadata>,
}

/// A whole CSI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Csi {
    /// log2 of the leaf bin size, in `1..=59` (with `min_shift + 3 * depth <= 62`).
    pub min_shift: u8,
    /// Number of bin levels below the root, in `1..=10`.
    pub depth: u8,
    /// Raw auxiliary header bytes (`l_aux` of them).
    pub aux: Vec<u8>,
    /// One entry per reference sequence, in reference-id order.
    pub refs: Vec<CsiRefIndex>,
    /// Count of reads with no coordinate (the optional trailing `u64`).
    pub n_no_coor: Option<u64>,
}

/// A refusal while reading, writing, or querying a CSI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CsiError {
    /// The index's BGZF container is invalid; the inner error names the rule and offset.
    Bgzf(BgzfError),
    /// The payload does not start with `CSI\1`.
    BadMagic,
    /// A field needs more bytes than the input holds.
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
    /// `min_shift` is outside `1..=59`.
    MinShift {
        /// The stored value.
        value: i32,
    },
    /// `depth` is outside `1..=10`.
    Depth {
        /// The stored value.
        value: i32,
    },
    /// `min_shift + 3 * depth` exceeds 62.
    Span {
        /// The `min_shift` that was refused.
        min_shift: u8,
        /// The `depth` that was refused.
        depth: u8,
    },
    /// A chunk's begin virtual offset is after its end.
    ChunkOrder {
        /// The reference the chunk belongs to.
        ref_id: usize,
        /// The bin holding the chunk.
        bin: u32,
    },
    /// The pseudo-bin has the wrong chunk count or (writer side) appears among the
    /// regular bins.
    PseudoBin {
        /// The reference the pseudo-bin belongs to.
        ref_id: usize,
        /// The chunk count that was found.
        n_chunk: usize,
    },
    /// A regular bin id appears more than once in one reference.
    DuplicateBin {
        /// The reference holding the duplicate bin.
        ref_id: usize,
        /// The duplicated bin id.
        bin: u32,
    },
    /// The pseudo-bin appears more than once in one reference.
    DuplicatePseudoBin {
        /// The reference holding the duplicate pseudo-bin.
        ref_id: usize,
    },
    /// A regular bin id is outside `0..bin_limit(depth)`.
    BinRange {
        /// The reference the bin belongs to.
        ref_id: usize,
        /// The offending bin id.
        bin: u32,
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
    /// A query named a reference id the index does not hold.
    RefOutOfRange {
        /// The requested reference id.
        ref_id: usize,
        /// How many references the index holds.
        n_refs: usize,
    },
}

impl CsiError {
    /// The stable error code, `BIO_ERR_CSI_*`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Bgzf(_) => "BIO_ERR_CSI_BGZF",
            Self::BadMagic => "BIO_ERR_CSI_MAGIC",
            Self::Truncated { .. } => "BIO_ERR_CSI_TRUNCATED",
            Self::NegativeCount { .. } => "BIO_ERR_CSI_NEGATIVE_COUNT",
            Self::MinShift { .. } => "BIO_ERR_CSI_MIN_SHIFT",
            Self::Depth { .. } => "BIO_ERR_CSI_DEPTH",
            Self::Span { .. } => "BIO_ERR_CSI_SPAN",
            Self::ChunkOrder { .. } => "BIO_ERR_CSI_CHUNK_ORDER",
            Self::PseudoBin { .. } => "BIO_ERR_CSI_PSEUDO_BIN",
            Self::DuplicateBin { .. } => "BIO_ERR_CSI_DUPLICATE_BIN",
            Self::DuplicatePseudoBin { .. } => "BIO_ERR_CSI_DUPLICATE_PSEUDO_BIN",
            Self::BinRange { .. } => "BIO_ERR_CSI_BIN_RANGE",
            Self::TrailingBytes { .. } => "BIO_ERR_CSI_TRAILING_BYTES",
            Self::TooLarge { .. } => "BIO_ERR_CSI_TOO_LARGE",
            Self::RefOutOfRange { .. } => "BIO_ERR_CSI_REF_RANGE",
        }
    }
}

impl fmt::Display for CsiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::Bgzf(e) => write!(f, "{code}: {e}"),
            Self::BadMagic => write!(f, "{code}: payload does not start with CSI\\1"),
            Self::Truncated { field } => {
                write!(f, "{code}: {field} runs past the end of the index")
            }
            Self::NegativeCount { field, value } => {
                write!(f, "{code}: {field} is negative ({value})")
            }
            Self::MinShift { value } => write!(f, "{code}: min_shift {value} is outside 1..=59"),
            Self::Depth { value } => write!(f, "{code}: depth {value} is outside 1..=10"),
            Self::Span { min_shift, depth } => {
                write!(
                    f,
                    "{code}: min_shift {min_shift} + 3 * depth {depth} exceeds 62"
                )
            }
            Self::ChunkOrder { ref_id, bin } => write!(
                f,
                "{code}: reference {ref_id} bin {bin} has a chunk whose begin is after its end"
            ),
            Self::PseudoBin { ref_id, n_chunk } => write!(
                f,
                "{code}: reference {ref_id} pseudo-bin is invalid (got {n_chunk} chunks)"
            ),
            Self::DuplicateBin { ref_id, bin } => {
                write!(f, "{code}: reference {ref_id} has duplicate bin {bin}")
            }
            Self::DuplicatePseudoBin { ref_id } => {
                write!(f, "{code}: reference {ref_id} has duplicate pseudo-bin")
            }
            Self::BinRange { ref_id, bin } => {
                write!(
                    f,
                    "{code}: reference {ref_id} bin {bin} is outside the depth's bin range"
                )
            }
            Self::TrailingBytes { extra } => write!(f, "{code}: {extra} bytes follow the index"),
            Self::TooLarge { field } => write!(f, "{code}: {field} does not fit a 32-bit count"),
            Self::RefOutOfRange { ref_id, n_refs } => {
                write!(
                    f,
                    "{code}: reference {ref_id} out of range ({n_refs} references)"
                )
            }
        }
    }
}

impl std::error::Error for CsiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgzf(e) => Some(e),
            _ => None,
        }
    }
}

/// Bounds-checked little-endian reader over the decompressed index payload.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Takes the next `n` bytes, or `Truncated` naming `field`.
    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], CsiError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(CsiError::Truncated { field })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(CsiError::Truncated { field })?;
        self.pos = end;
        Ok(slice)
    }

    /// Takes exactly `N` bytes as an array.
    fn array<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N], CsiError> {
        let slice = self.take(N, field)?;
        let mut out = [0_u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, CsiError> {
        Ok(u32::from_le_bytes(self.array(field)?))
    }

    fn read_i32(&mut self, field: &'static str) -> Result<i32, CsiError> {
        Ok(i32::from_le_bytes(self.array(field)?))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64, CsiError> {
        Ok(u64::from_le_bytes(self.array(field)?))
    }

    /// Reads a 32-bit count that must not be negative.
    fn read_count(&mut self, field: &'static str) -> Result<usize, CsiError> {
        let value = self.read_i32(field)?;
        usize::try_from(value).map_err(|_| CsiError::NegativeCount { field, value })
    }

    /// Bytes not yet consumed.
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

/// Reads a CSI index from its raw (BGZF-compressed) bytes.
///
/// # Errors
///
/// Returns [`CsiError::Bgzf`] when the container is not valid BGZF, [`CsiError::BadMagic`]
/// for a wrong magic, [`CsiError::MinShift`], [`CsiError::Depth`], or [`CsiError::Span`]
/// for an out-of-range geometry, [`CsiError::Truncated`] when any field runs past the end,
/// [`CsiError::NegativeCount`] for a negative count, [`CsiError::ChunkOrder`] for a chunk
/// with begin after end, [`CsiError::PseudoBin`], [`CsiError::DuplicatePseudoBin`],
/// [`CsiError::DuplicateBin`], or [`CsiError::BinRange`] for a bad or duplicate bin id,
/// and [`CsiError::TrailingBytes`] for bytes after the optional `n_no_coor` field.
pub fn read_csi(bytes: &[u8]) -> Result<Csi, CsiError> {
    let payload = bgzf::decompress(bytes).map_err(CsiError::Bgzf)?;
    let mut cur = Cursor {
        bytes: payload.as_slice(),
        pos: 0,
    };
    if cur.array::<4>("magic")? != MAGIC {
        return Err(CsiError::BadMagic);
    }
    let min_shift = cur.read_i32("min_shift")?;
    let depth = cur.read_i32("depth")?;
    let (min_shift, depth) = geometry_from_disk(min_shift, depth)?;
    let l_aux = cur.read_count("l_aux")?;
    let aux = cur.take(l_aux, "aux")?.to_vec();
    let n_ref = cur.read_count("n_ref")?;
    let mut refs = Vec::new();
    for ref_id in 0..n_ref {
        refs.push(read_ref(&mut cur, ref_id, depth)?);
    }
    let n_no_coor = read_trailer(&mut cur)?;
    Ok(Csi {
        min_shift,
        depth,
        aux,
        refs,
        n_no_coor,
    })
}

/// Reads one reference's bins; the pseudo-bin is lifted into the metadata.
fn read_ref(cur: &mut Cursor<'_>, ref_id: usize, depth: u8) -> Result<CsiRefIndex, CsiError> {
    let pseudo = pseudo_bin(depth);
    let limit = bin_limit(depth);
    let n_bin = cur.read_count("n_bin")?;
    let mut bins = Vec::new();
    let mut seen_bins = BTreeSet::new();
    let mut metadata = None;
    for _ in 0..n_bin {
        read_bin_entry(
            cur,
            ref_id,
            pseudo,
            limit,
            &mut bins,
            &mut seen_bins,
            &mut metadata,
        )?;
    }
    Ok(CsiRefIndex { bins, metadata })
}

/// Reads one CSI bin entry (pseudo-bin or unique regular bin `< limit`).
fn read_bin_entry(
    cur: &mut Cursor<'_>,
    ref_id: usize,
    pseudo: u32,
    limit: u32,
    bins: &mut Vec<CsiBin>,
    seen_bins: &mut BTreeSet<u32>,
    metadata: &mut Option<RefMetadata>,
) -> Result<(), CsiError> {
    let id = cur.read_u32("bin")?;
    let loffset = VirtualOffset(cur.read_u64("loffset")?);
    let n_chunk = cur.read_count("n_chunk")?;
    if id == pseudo {
        if metadata.is_some() {
            return Err(CsiError::DuplicatePseudoBin { ref_id });
        }
        if n_chunk != 2 {
            return Err(CsiError::PseudoBin { ref_id, n_chunk });
        }
        *metadata = Some(read_metadata(cur, ref_id, pseudo)?);
        return Ok(());
    }
    if id >= limit {
        return Err(CsiError::BinRange { ref_id, bin: id });
    }
    if !seen_bins.insert(id) {
        return Err(CsiError::DuplicateBin { ref_id, bin: id });
    }
    let chunks = read_chunks(cur, ref_id, id, n_chunk)?;
    bins.push(CsiBin {
        id,
        loffset,
        chunks,
    });
    Ok(())
}

/// Reads the body of the pseudo-bin: two chunk pairs of `u64`s, enforcing `ref_beg <= ref_end`.
fn read_metadata(
    cur: &mut Cursor<'_>,
    ref_id: usize,
    pseudo: u32,
) -> Result<RefMetadata, CsiError> {
    let ref_beg = VirtualOffset(cur.read_u64("pseudo_bin")?);
    let ref_end = VirtualOffset(cur.read_u64("pseudo_bin")?);
    let n_mapped = cur.read_u64("pseudo_bin")?;
    let n_unmapped = cur.read_u64("pseudo_bin")?;
    if ref_beg > ref_end {
        return Err(CsiError::ChunkOrder {
            ref_id,
            bin: pseudo,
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
) -> Result<Vec<Chunk>, CsiError> {
    let mut chunks = Vec::new();
    for _ in 0..n {
        let begin = VirtualOffset(cur.read_u64("chunk_beg")?);
        let end = VirtualOffset(cur.read_u64("chunk_end")?);
        if begin > end {
            return Err(CsiError::ChunkOrder { ref_id, bin });
        }
        chunks.push(Chunk { begin, end });
    }
    Ok(chunks)
}

/// Reads the optional trailing `n_no_coor`: absent (`None`), exactly 8 bytes, or an error.
fn read_trailer(cur: &mut Cursor<'_>) -> Result<Option<u64>, CsiError> {
    match cur.remaining() {
        0 => Ok(None),
        1..=7 => Err(CsiError::Truncated { field: "n_no_coor" }),
        8 => Ok(Some(cur.read_u64("n_no_coor")?)),
        extra => Err(CsiError::TrailingBytes { extra: extra - 8 }),
    }
}

/// Writes a CSI index as BGZF. The output is a pure function of `csi`.
///
/// Each reference's pseudo-bin, if any, is written after its regular bins with a zero
/// `loffset`.
///
/// # Errors
///
/// Returns [`CsiError::MinShift`], [`CsiError::Depth`], or [`CsiError::Span`] for an
/// invalid geometry, [`CsiError::TooLarge`] when a count exceeds `i32::MAX`,
/// [`CsiError::ChunkOrder`] for a chunk with begin after end, [`CsiError::PseudoBin`]
/// when a regular bin carries the pseudo-bin id, [`CsiError::DuplicateBin`] when a
/// regular bin id appears more than once in a reference, and [`CsiError::BinRange`] for
/// a bin id at or above `bin_limit(depth)`.
pub fn write_csi(csi: &Csi) -> Result<Vec<u8>, CsiError> {
    validate_geometry(csi.min_shift, csi.depth)?;
    let mut payload = Vec::new();
    payload.extend_from_slice(&MAGIC);
    payload.extend_from_slice(&i32::from(csi.min_shift).to_le_bytes());
    payload.extend_from_slice(&i32::from(csi.depth).to_le_bytes());
    put_count(&mut payload, csi.aux.len(), "l_aux")?;
    payload.extend_from_slice(&csi.aux);
    put_count(&mut payload, csi.refs.len(), "n_ref")?;
    for (ref_id, index) in csi.refs.iter().enumerate() {
        write_ref(&mut payload, ref_id, index, csi.depth)?;
    }
    if let Some(n) = csi.n_no_coor {
        payload.extend_from_slice(&n.to_le_bytes());
    }
    Ok(bgzf::compress(&payload))
}

/// Appends a 32-bit count, refusing values that do not fit.
fn put_count(out: &mut Vec<u8>, n: usize, field: &'static str) -> Result<(), CsiError> {
    let value = i32::try_from(n).map_err(|_| CsiError::TooLarge { field })?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Appends one reference: regular bins, then the pseudo-bin.
fn write_ref(
    out: &mut Vec<u8>,
    ref_id: usize,
    index: &CsiRefIndex,
    depth: u8,
) -> Result<(), CsiError> {
    let pseudo = pseudo_bin(depth);
    let limit = bin_limit(depth);
    put_count(
        out,
        index.bins.len() + usize::from(index.metadata.is_some()),
        "n_bin",
    )?;
    let mut seen_bins = BTreeSet::new();
    for bin in &index.bins {
        if bin.id != pseudo && bin.id < limit && !seen_bins.insert(bin.id) {
            return Err(CsiError::DuplicateBin {
                ref_id,
                bin: bin.id,
            });
        }
        write_bin(out, ref_id, bin, pseudo, limit)?;
    }
    if let Some(m) = index.metadata {
        write_metadata(out, ref_id, m, pseudo)?;
    }
    Ok(())
}

/// Appends one regular bin, its `loffset`, and its chunks.
fn write_bin(
    out: &mut Vec<u8>,
    ref_id: usize,
    bin: &CsiBin,
    pseudo: u32,
    limit: u32,
) -> Result<(), CsiError> {
    if bin.id == pseudo {
        return Err(CsiError::PseudoBin {
            ref_id,
            n_chunk: bin.chunks.len(),
        });
    }
    if bin.id >= limit {
        return Err(CsiError::BinRange {
            ref_id,
            bin: bin.id,
        });
    }
    out.extend_from_slice(&bin.id.to_le_bytes());
    out.extend_from_slice(&bin.loffset.0.to_le_bytes());
    put_count(out, bin.chunks.len(), "n_chunk")?;
    for chunk in &bin.chunks {
        if chunk.begin > chunk.end {
            return Err(CsiError::ChunkOrder {
                ref_id,
                bin: bin.id,
            });
        }
        out.extend_from_slice(&chunk.begin.0.to_le_bytes());
        out.extend_from_slice(&chunk.end.0.to_le_bytes());
    }
    Ok(())
}

/// Appends the pseudo-bin carrying `RefMetadata` (`ref_beg <= ref_end`).
fn write_metadata(
    out: &mut Vec<u8>,
    ref_id: usize,
    m: RefMetadata,
    pseudo: u32,
) -> Result<(), CsiError> {
    if m.ref_beg > m.ref_end {
        return Err(CsiError::ChunkOrder {
            ref_id,
            bin: pseudo,
        });
    }
    out.extend_from_slice(&pseudo.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    put_count(out, 2, "n_chunk")?;
    for value in [m.ref_beg.0, m.ref_end.0, m.n_mapped, m.n_unmapped] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

impl Csi {
    /// The chunks that may hold records overlapping `[beg, end)` on reference `ref_id`.
    ///
    /// A bin is selected when it covers some base of the range. The query lower bound
    /// `min_off` is the `loffset` of the deepest present bin along the leaf-to-root
    /// ancestor chain covering `beg` (matching htslib `hts_itr_query` and CSIv1 §2,
    /// where `loffset` is the virtual offset of the first record overlapping that bin).
    /// Chunks with `end <= min_off` are pruned, and the remaining chunks are sorted by
    /// `begin` and merged where they overlap or touch. An empty range (`beg >= end`) or a
    /// range starting at or past `2^(min_shift + 3 * depth)` yields no chunks.
    ///
    /// # Errors
    ///
    /// Returns [`CsiError::RefOutOfRange`] when `ref_id` names no reference, and the
    /// geometry errors of [`write_csi`] when the index's `min_shift`/`depth` are invalid.
    pub fn query_chunks(&self, ref_id: usize, beg: u64, end: u64) -> Result<Vec<Chunk>, CsiError> {
        let index = self.refs.get(ref_id).ok_or(CsiError::RefOutOfRange {
            ref_id,
            n_refs: self.refs.len(),
        })?;
        validate_geometry(self.min_shift, self.depth)?;
        let span = 1_u64 << (u32::from(self.min_shift) + 3 * u32::from(self.depth));
        if beg >= end || beg >= span {
            return Ok(Vec::new());
        }
        let min_off = min_offset_for_beg(&index.bins, beg, self.min_shift, self.depth);
        let chunks: Vec<Chunk> = index
            .bins
            .iter()
            .filter(|bin| bin_overlaps(bin.id, beg, end, self.min_shift, self.depth))
            .flat_map(|bin| bin.chunks.iter().copied().filter(move |c| c.end > min_off))
            .collect();
        Ok(merge_chunks(chunks))
    }
}

/// Round-trip, region-query, and refusal tests.
#[cfg(test)]
mod tests {
    use super::*;

    fn ok<T, E: fmt::Debug>(r: Result<T, E>) -> T {
        match r {
            Ok(v) => v,
            Err(e) => panic!("expected Ok, got {e:?}"),
        }
    }

    fn err<T: fmt::Debug, E>(r: Result<T, E>) -> E {
        match r {
            Ok(v) => panic!("expected Err, got Ok({v:?})"),
            Err(e) => e,
        }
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

    fn bin(id: u32, loffset: u64, chunks: Vec<Chunk>) -> CsiBin {
        CsiBin {
            id,
            loffset: vo(loffset),
            chunks,
        }
    }

    fn push_i32(p: &mut Vec<u8>, v: i32) {
        p.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(p: &mut Vec<u8>, v: u32) {
        p.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u64(p: &mut Vec<u8>, v: u64) {
        p.extend_from_slice(&v.to_le_bytes());
    }

    /// Magic, `min_shift`, `depth`, `l_aux`, and the aux bytes; the caller appends `n_ref`.
    fn header(min_shift: i32, depth: i32, l_aux: i32, aux: &[u8]) -> Vec<u8> {
        let mut p = MAGIC.to_vec();
        push_i32(&mut p, min_shift);
        push_i32(&mut p, depth);
        push_i32(&mut p, l_aux);
        p.extend_from_slice(aux);
        p
    }

    fn sample_csi() -> Csi {
        Csi {
            min_shift: 14,
            depth: 5,
            aux: b"aux!".to_vec(),
            refs: vec![
                CsiRefIndex {
                    bins: vec![
                        bin(0, 0x10, vec![chunk(0x10, 0x90)]),
                        bin(4681, 0x10, vec![chunk(0x10, 0x50), chunk(0x60, 0x90)]),
                        bin(37_448, 0x20, vec![chunk(0x20, 0x30)]),
                    ],
                    metadata: Some(RefMetadata {
                        ref_beg: vo(0x10),
                        ref_end: vo(0x90),
                        n_mapped: 12,
                        n_unmapped: 3,
                    }),
                },
                CsiRefIndex {
                    bins: Vec::new(),
                    metadata: None,
                },
            ],
            n_no_coor: Some(7),
        }
    }

    #[test]
    fn bin_limit_and_pseudo_bin_match_the_formula() {
        assert_eq!(bin_limit(1), 9);
        assert_eq!(bin_limit(5), 37_449);
        assert_eq!(pseudo_bin(5), 37_450);
        assert_eq!(bin_limit(10), 1_227_133_513);
    }

    #[test]
    fn empty_csi_round_trips_and_is_just_the_header() {
        let csi = Csi {
            min_shift: 14,
            depth: 5,
            aux: Vec::new(),
            refs: Vec::new(),
            n_no_coor: None,
        };
        let bytes = ok(write_csi(&csi));
        let payload = ok(bgzf::decompress(&bytes));
        // magic + min_shift + depth + l_aux + n_ref
        assert_eq!(payload.len(), 20);
        assert_eq!(&payload[..4], b"CSI\x01");
        assert_eq!(ok(read_csi(&bytes)), csi);
    }

    #[test]
    fn multi_ref_round_trip_with_aux_pseudo_bin_and_n_no_coor() {
        let csi = sample_csi();
        let bytes = ok(write_csi(&csi));
        let back = ok(read_csi(&bytes));
        assert_eq!(back, csi);
        assert_eq!(back.aux, b"aux!");
        assert_eq!(back.n_no_coor, Some(7));
        assert_eq!(back.refs[0].metadata.map(|m| m.n_mapped), Some(12));
        assert_eq!(write_csi(&back).map(|b| b == bytes), Ok(true));
    }

    #[test]
    fn reg2bins_matches_bai_at_min_shift_14_depth_5() {
        let ranges: [(u32, u32); 6] = [
            (0, 1),
            (0, 16_384),
            (16_383, 16_385),
            (1_000, 5_000_000),
            ((1 << 29) - 1, 1 << 29),
            (0, 1 << 29),
        ];
        for (beg, end) in ranges {
            let expected = crate::bai::reg2bins(beg, end);
            assert_eq!(
                reg2bins(u64::from(beg), u64::from(end), 14, 5),
                expected,
                "range {beg}..{end}"
            );
        }
    }

    #[test]
    fn reg2bins_deep_coordinates_above_2_pow_29_at_depth_6() {
        // Span is 2^32; the root and five levels are below the BAI limit.
        assert_eq!(
            reg2bins(1 << 30, (1 << 30) + 100, 14, 6),
            vec![0, 3, 25, 201, 1609, 12_873, 102_985]
        );
        // A range straddling 2^29 touches two bins per level.
        assert_eq!(
            reg2bins((1 << 29) - 1, (1 << 29) + 1, 14, 6),
            vec![0, 1, 2, 16, 17, 136, 137, 1096, 1097, 8776, 8777, 70_216, 70_217]
        );
    }

    #[test]
    fn reg2bins_rejects_empty_range_and_invalid_geometry() {
        assert!(reg2bins(10, 10, 14, 5).is_empty());
        assert!(reg2bins(0, 10, 0, 5).is_empty());
        assert!(reg2bins(0, 10, 14, 11).is_empty());
    }

    #[test]
    fn bin_overlaps_agrees_with_reg2bins_for_every_bin() {
        let ranges = [
            (0, 1),
            (7, 8),
            (8, 9),
            (0, 512),
            (100, 300),
            (511, 512),
            (63, 65),
        ];
        for (beg, end) in ranges {
            let wanted = reg2bins(beg, end, 3, 2);
            for id in 0..bin_limit(2) {
                assert_eq!(
                    wanted.contains(&id),
                    bin_overlaps(id, beg, end, 3, 2),
                    "bin {id} for {beg}..{end}"
                );
            }
        }
    }

    fn query_csi() -> Csi {
        Csi {
            min_shift: 14,
            depth: 5,
            aux: Vec::new(),
            refs: vec![CsiRefIndex {
                bins: vec![
                    // Root bin covers [0, 2^29): early chunk 0x010..0x080 holds records
                    // ending before 16384; later chunk 0x100..0x200 spans past 16384.
                    bin(0, 0x010, vec![chunk(0x010, 0x080), chunk(0x100, 0x200)]),
                    // Leaf 4681 covers [0, 16384): first overlapping record is at 0x010.
                    bin(
                        4681,
                        0x010,
                        vec![
                            chunk(0x170, 0x200),
                            chunk(0x100, 0x180),
                            chunk(0x300, 0x400),
                        ],
                    ),
                    // Leaf 4682 covers [16384, 32768): first overlapping record is at 0x100
                    // (the spanning root record), so early root chunk 0x010..0x080 is pruned.
                    bin(4682, 0x100, vec![chunk(0x500, 0x600)]),
                ],
                metadata: None,
            }],
            n_no_coor: None,
        }
    }

    #[test]
    fn query_prunes_by_loffset_and_merges_overlaps() {
        let csi = query_csi();
        // Query [0, 100): leaf 4681 has loffset 0x010; early root chunk 0x010..0x080
        // (end > 0x010) is kept alongside merged 0x100..0x200 and 0x300..0x400.
        assert_eq!(
            ok(csi.query_chunks(0, 0, 100)),
            vec![
                chunk(0x010, 0x080),
                chunk(0x100, 0x200),
                chunk(0x300, 0x400)
            ]
        );
    }

    #[test]
    fn query_selects_only_bins_that_cover_the_range() {
        let csi = query_csi();
        // Leaf 4682 covers [16384, 32768) with loffset 0x100: root chunk 0x010..0x080
        // (end <= 0x100) is pruned while spanning root chunk 0x100..0x200 and leaf 4682 survive.
        assert_eq!(
            ok(csi.query_chunks(0, 16_384, 20_000)),
            vec![chunk(0x100, 0x200), chunk(0x500, 0x600)]
        );
        assert!(ok(csi.query_chunks(0, 50, 50)).is_empty());
    }

    #[test]
    fn query_refuses_unknown_reference() {
        assert_eq!(
            err(query_csi().query_chunks(3, 0, 10)),
            CsiError::RefOutOfRange {
                ref_id: 3,
                n_refs: 1
            }
        );
    }

    #[test]
    fn query_refuses_invalid_geometry() {
        let mut csi = query_csi();
        csi.depth = 0;
        assert_eq!(
            err(csi.query_chunks(0, 0, 10)),
            CsiError::Depth { value: 0 }
        );
    }

    #[test]
    fn rejects_non_bgzf_input() {
        assert!(matches!(
            err(read_csi(b"CSI\x01 not bgzf")),
            CsiError::Bgzf(_)
        ));
        assert!(matches!(err(read_csi(&[])), CsiError::Bgzf(_)));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut p = header(14, 5, 0, &[]);
        push_i32(&mut p, 0);
        p[0] = b'B';
        assert_eq!(err(read_csi(&bgzf::compress(&p))), CsiError::BadMagic);
    }

    #[test]
    fn rejects_out_of_range_geometry() {
        let cases = [
            (0, 5, CsiError::MinShift { value: 0 }),
            (60, 1, CsiError::MinShift { value: 60 }),
            (-1, 5, CsiError::MinShift { value: -1 }),
            (14, 0, CsiError::Depth { value: 0 }),
            (14, 11, CsiError::Depth { value: 11 }),
            (14, -3, CsiError::Depth { value: -3 }),
            (
                33,
                10,
                CsiError::Span {
                    min_shift: 33,
                    depth: 10,
                },
            ),
        ];
        for (min_shift, depth, expected) in cases {
            let mut p = header(min_shift, depth, 0, &[]);
            push_i32(&mut p, 0);
            assert_eq!(err(read_csi(&bgzf::compress(&p))), expected);
        }
    }

    #[test]
    fn accepts_the_largest_geometry() {
        // Exact MAX_SPAN = 62 boundaries: (32, 10) and (59, 1), plus (30, 10).
        for (min_shift, depth) in [(32_u8, 10_u8), (59, 1), (30, 10)] {
            let mut p = header(i32::from(min_shift), i32::from(depth), 0, &[]);
            push_i32(&mut p, 0);
            let csi = ok(read_csi(&bgzf::compress(&p)));
            assert_eq!((csi.min_shift, csi.depth), (min_shift, depth));
        }
    }

    #[test]
    fn rejects_negative_counts() {
        let mut aux = header(14, 5, -1, &[]);
        push_i32(&mut aux, 0);
        assert_eq!(
            err(read_csi(&bgzf::compress(&aux))),
            CsiError::NegativeCount {
                field: "l_aux",
                value: -1
            }
        );

        let mut n_ref = header(14, 5, 0, &[]);
        push_i32(&mut n_ref, -1);
        assert_eq!(
            err(read_csi(&bgzf::compress(&n_ref))),
            CsiError::NegativeCount {
                field: "n_ref",
                value: -1
            }
        );

        let mut n_bin = header(14, 5, 0, &[]);
        push_i32(&mut n_bin, 1);
        push_i32(&mut n_bin, -1);
        assert_eq!(
            err(read_csi(&bgzf::compress(&n_bin))),
            CsiError::NegativeCount {
                field: "n_bin",
                value: -1
            }
        );

        let mut n_chunk = header(14, 5, 0, &[]);
        push_i32(&mut n_chunk, 1);
        push_i32(&mut n_chunk, 1);
        push_u32(&mut n_chunk, 0);
        push_u64(&mut n_chunk, 0);
        push_i32(&mut n_chunk, -1);
        assert_eq!(
            err(read_csi(&bgzf::compress(&n_chunk))),
            CsiError::NegativeCount {
                field: "n_chunk",
                value: -1
            }
        );
    }

    #[test]
    fn rejects_chunk_with_begin_after_end() {
        let mut p = header(14, 5, 0, &[]);
        push_i32(&mut p, 1);
        push_i32(&mut p, 1);
        push_u32(&mut p, 0);
        push_u64(&mut p, 0);
        push_i32(&mut p, 1);
        push_u64(&mut p, 0x20);
        push_u64(&mut p, 0x10);
        assert_eq!(
            err(read_csi(&bgzf::compress(&p))),
            CsiError::ChunkOrder { ref_id: 0, bin: 0 }
        );
    }

    #[test]
    fn rejects_bad_pseudo_bin_and_out_of_range_bin_on_read() {
        let mut pseudo = header(14, 5, 0, &[]);
        push_i32(&mut pseudo, 1);
        push_i32(&mut pseudo, 1);
        push_u32(&mut pseudo, 37_450);
        push_u64(&mut pseudo, 0);
        push_i32(&mut pseudo, 3);
        assert_eq!(
            err(read_csi(&bgzf::compress(&pseudo))),
            CsiError::PseudoBin {
                ref_id: 0,
                n_chunk: 3
            }
        );

        // 37449 == bin_limit(5) is one past the last regular bin id.
        let mut bin = header(14, 5, 0, &[]);
        push_i32(&mut bin, 1);
        push_i32(&mut bin, 1);
        push_u32(&mut bin, 37_449);
        push_u64(&mut bin, 0);
        push_i32(&mut bin, 0);
        assert_eq!(
            err(read_csi(&bgzf::compress(&bin))),
            CsiError::BinRange {
                ref_id: 0,
                bin: 37_449
            }
        );
    }

    #[test]
    fn rejects_every_truncation_of_a_valid_payload() {
        let csi = Csi {
            n_no_coor: None,
            ..sample_csi()
        };
        let payload = ok(bgzf::decompress(&ok(write_csi(&csi))));
        for cut in 0..payload.len() {
            let truncated = bgzf::compress(&payload[..cut]);
            assert!(
                matches!(err(read_csi(&truncated)), CsiError::Truncated { .. }),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn rejects_trailing_bytes_and_partial_trailer() {
        let mut nine = ok(bgzf::decompress(&ok(write_csi(&Csi {
            min_shift: 14,
            depth: 5,
            aux: Vec::new(),
            refs: Vec::new(),
            n_no_coor: None,
        }))));
        nine.extend_from_slice(&[0_u8; 9]);
        assert_eq!(
            err(read_csi(&bgzf::compress(&nine))),
            CsiError::TrailingBytes { extra: 1 }
        );

        let mut three = ok(bgzf::decompress(&ok(write_csi(&Csi {
            min_shift: 14,
            depth: 5,
            aux: Vec::new(),
            refs: Vec::new(),
            n_no_coor: None,
        }))));
        three.extend_from_slice(&[0_u8; 3]);
        assert_eq!(
            err(read_csi(&bgzf::compress(&three))),
            CsiError::Truncated { field: "n_no_coor" }
        );
    }

    #[test]
    fn writer_refuses_invalid_input() {
        let mut csi = sample_csi();
        csi.min_shift = 0;
        assert_eq!(err(write_csi(&csi)), CsiError::MinShift { value: 0 });

        let mut csi = sample_csi();
        csi.min_shift = 33;
        csi.depth = 10;
        assert_eq!(
            err(write_csi(&csi)),
            CsiError::Span {
                min_shift: 33,
                depth: 10
            }
        );

        let mut csi = sample_csi();
        csi.refs[0].bins[0].chunks = vec![chunk(0x20, 0x10)];
        assert_eq!(
            err(write_csi(&csi)),
            CsiError::ChunkOrder { ref_id: 0, bin: 0 }
        );

        let mut csi = sample_csi();
        csi.refs[0].metadata = Some(RefMetadata {
            ref_beg: vo(0x90),
            ref_end: vo(0x10),
            n_mapped: 1,
            n_unmapped: 0,
        });
        assert_eq!(
            err(write_csi(&csi)),
            CsiError::ChunkOrder {
                ref_id: 0,
                bin: 37_450
            }
        );

        let mut csi = sample_csi();
        csi.refs[0].bins.push(bin(37_450, 0, Vec::new()));
        assert_eq!(
            err(write_csi(&csi)),
            CsiError::PseudoBin {
                ref_id: 0,
                n_chunk: 0
            }
        );

        let mut csi = sample_csi();
        csi.refs[0].bins.push(bin(40_000, 0, Vec::new()));
        assert_eq!(
            err(write_csi(&csi)),
            CsiError::BinRange {
                ref_id: 0,
                bin: 40_000
            }
        );

        let mut buf = Vec::new();
        assert_eq!(
            err(put_count(&mut buf, usize::MAX, "n_bin")),
            CsiError::TooLarge { field: "n_bin" }
        );
    }

    #[test]
    fn query_preserves_spanning_ancestors_prunes_by_deepest_present_loffset_and_sorts_unsorted_bins(
    ) {
        // Physically consistent CSIv1 (min_shift=14, depth=5) index with bins stored in
        // non-ascending order to verify both htslib leaf-to-root min_off lookup and sorting:
        // - Record A: [0, 2^26 + 100) at 0x010..0x040 -> stored in root bin 0 (crosses 2^26).
        // - Record B: [2^26 + 100, 2^26 + 16000) at 0x100..0x140 -> stored in ancestor bin 2.
        // - Record C: [2^26 + 16384, 2^26 + 20000) at 0x150..0x220 -> stored in leaf 8778.
        // - Record D: [2^26 + 16000, 2^26 + 40000) at 0x160..0x240 -> stored in root bin 0.
        const HALF: u64 = 1 << 26;
        let leaf_at_half: u32 = 4681 + 4096; // 8777: [2^26, 2^26 + 16384)
        let leaf_next = leaf_at_half + 1; // 8778: [2^26 + 16384, 2^26 + 32768)
        let csi = Csi {
            min_shift: 14,
            depth: 5,
            aux: Vec::new(),
            refs: vec![CsiRefIndex {
                // Intentionally unsorted bin & chunk order.
                bins: vec![
                    bin(leaf_next, 0x150, vec![chunk(0x150, 0x220)]),
                    // Ancestor bin 2 covers [2^26, 2 * 2^26); Record A overlaps it,
                    // while Record B at 0x100..0x140 is stored in bin 2.
                    bin(2, 0x100, vec![chunk(0x100, 0x140)]),
                    // Leaf 8777 covers [2^26, 2^26 + 16384): Record A overlaps it, so its
                    // CSIv1 loffset is 0x010 (even though ancestor bin 2 has loffset 0x100).
                    bin(leaf_at_half, 0x010, vec![chunk(0x110, 0x130)]),
                    bin(0, 0x010, vec![chunk(0x160, 0x240), chunk(0x010, 0x040)]),
                ],
                metadata: None,
            }],
            n_no_coor: None,
        };
        // (1) Query [2^26, 2^26 + 100): deepest present bin is leaf 8777 (loffset=0x010, NOT
        //     max with ancestor bin 2's 0x100). Record A (0x010..0x040) in root bin 0 is KEPT,
        //     and output chunks are sorted and merged despite unsorted bin/chunk storage.
        assert_eq!(
            ok(csi.query_chunks(0, HALF, HALF + 100)),
            vec![
                chunk(0x010, 0x040),
                chunk(0x100, 0x140),
                chunk(0x160, 0x240)
            ]
        );
        // (2) Query [2^26 + 16384, 2^26 + 20000): deepest present bin is leaf 8778 (loffset=0x150).
        //     Record A (0x010..0x040) and Record B (0x100..0x140) end <= 0x150 and are pruned;
        //     Record C (0x150..0x220) and Record D (0x160..0x240) survive and merge.
        assert_eq!(
            ok(csi.query_chunks(0, HALF + 16_384, HALF + 20_000)),
            vec![chunk(0x150, 0x240)]
        );
        // (3) Query [2^26 + 32768, 2^26 + 40000): leaf 8779 is absent, so min_off walks up to
        //     ancestor bin 2 (loffset=0x100), pruning Record A (0x010..0x040) while keeping
        //     Record B (0x100..0x140) and Record D (0x160..0x240).
        assert_eq!(
            ok(csi.query_chunks(0, HALF + 32_768, HALF + 40_000)),
            vec![chunk(0x100, 0x140), chunk(0x160, 0x240)]
        );
        // (4) Querying past the index span (2^29) returns empty.
        assert!(ok(csi.query_chunks(0, 1 << 29, (1 << 29) + 100)).is_empty());
        assert!(reg2bins(1 << 29, (1 << 29) + 100, 14, 5).is_empty());
    }

    #[test]
    fn rejects_duplicate_and_reversed_pseudo_bin_and_cursor_overflow() {
        // Duplicate pseudo-bin on one reference.
        let mut dup = header(14, 5, 0, &[]);
        push_i32(&mut dup, 1);
        push_i32(&mut dup, 2);
        for _ in 0..2 {
            push_u32(&mut dup, 37_450);
            push_u64(&mut dup, 0);
            push_i32(&mut dup, 2);
            for v in [0x10_u64, 0x20, 1, 0] {
                push_u64(&mut dup, v);
            }
        }
        assert_eq!(
            err(read_csi(&bgzf::compress(&dup))),
            CsiError::DuplicatePseudoBin { ref_id: 0 }
        );

        // Duplicate regular bin on read and write.
        let mut dup_bin = header(14, 5, 0, &[]);
        push_i32(&mut dup_bin, 1);
        push_i32(&mut dup_bin, 2);
        for _ in 0..2 {
            push_u32(&mut dup_bin, 4681);
            push_u64(&mut dup_bin, 0);
            push_i32(&mut dup_bin, 0);
        }
        assert_eq!(
            err(read_csi(&bgzf::compress(&dup_bin))),
            CsiError::DuplicateBin {
                ref_id: 0,
                bin: 4681
            }
        );

        let mut dup_wbin = sample_csi();
        dup_wbin.refs[0].bins.push(bin(0, 0, Vec::new()));
        assert_eq!(
            err(write_csi(&dup_wbin)),
            CsiError::DuplicateBin { ref_id: 0, bin: 0 }
        );

        // Pseudo-bin with ref_beg > ref_end.
        let mut rev = header(14, 5, 0, &[]);
        push_i32(&mut rev, 1);
        push_i32(&mut rev, 1);
        push_u32(&mut rev, 37_450);
        push_u64(&mut rev, 0);
        push_i32(&mut rev, 2);
        for v in [0x90_u64, 0x10, 1, 0] {
            push_u64(&mut rev, v);
        }
        assert_eq!(
            err(read_csi(&bgzf::compress(&rev))),
            CsiError::ChunkOrder {
                ref_id: 0,
                bin: 37_450
            }
        );

        // Cursor::take arithmetic overflow guard.
        let mut cur = Cursor {
            bytes: &[1, 2, 3, 4],
            pos: 2,
        };
        assert_eq!(
            err(cur.take(usize::MAX, "aux")),
            CsiError::Truncated { field: "aux" }
        );
    }

    #[test]
    fn all_error_variants_have_stable_codes_display_and_source() {
        use std::error::Error as _;

        let bgzf_err = err(bgzf::decompress(&[]));
        let variants: [(CsiError, &str, bool); 15] = [
            (CsiError::Bgzf(bgzf_err), "BIO_ERR_CSI_BGZF", true),
            (CsiError::BadMagic, "BIO_ERR_CSI_MAGIC", false),
            (
                CsiError::Truncated { field: "aux" },
                "BIO_ERR_CSI_TRUNCATED",
                false,
            ),
            (
                CsiError::NegativeCount {
                    field: "n_ref",
                    value: -1,
                },
                "BIO_ERR_CSI_NEGATIVE_COUNT",
                false,
            ),
            (
                CsiError::MinShift { value: 0 },
                "BIO_ERR_CSI_MIN_SHIFT",
                false,
            ),
            (CsiError::Depth { value: 0 }, "BIO_ERR_CSI_DEPTH", false),
            (
                CsiError::Span {
                    min_shift: 33,
                    depth: 10,
                },
                "BIO_ERR_CSI_SPAN",
                false,
            ),
            (
                CsiError::ChunkOrder { ref_id: 0, bin: 1 },
                "BIO_ERR_CSI_CHUNK_ORDER",
                false,
            ),
            (
                CsiError::PseudoBin {
                    ref_id: 0,
                    n_chunk: 3,
                },
                "BIO_ERR_CSI_PSEUDO_BIN",
                false,
            ),
            (
                CsiError::DuplicateBin { ref_id: 0, bin: 1 },
                "BIO_ERR_CSI_DUPLICATE_BIN",
                false,
            ),
            (
                CsiError::DuplicatePseudoBin { ref_id: 0 },
                "BIO_ERR_CSI_DUPLICATE_PSEUDO_BIN",
                false,
            ),
            (
                CsiError::BinRange {
                    ref_id: 0,
                    bin: 37_449,
                },
                "BIO_ERR_CSI_BIN_RANGE",
                false,
            ),
            (
                CsiError::TrailingBytes { extra: 4 },
                "BIO_ERR_CSI_TRAILING_BYTES",
                false,
            ),
            (
                CsiError::TooLarge { field: "l_aux" },
                "BIO_ERR_CSI_TOO_LARGE",
                false,
            ),
            (
                CsiError::RefOutOfRange {
                    ref_id: 2,
                    n_refs: 1,
                },
                "BIO_ERR_CSI_REF_RANGE",
                false,
            ),
        ];
        for (e, code, has_source) in variants {
            assert_eq!(e.code(), code);
            assert!(e.to_string().starts_with(code), "display was: {e}");
            assert_eq!(e.source().is_some(), has_source);
        }
    }

    mod prop {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn read_csi_never_panics_on_arbitrary_bytes(data in proptest::collection::vec(any::<u8>(), 0..256)) {
                let _ = read_csi(&data);
            }

            #[test]
            fn read_csi_never_panics_on_magic_framed_bgzf(tail in proptest::collection::vec(any::<u8>(), 0..256)) {
                let mut payload = MAGIC.to_vec();
                payload.extend_from_slice(&tail);
                let compressed = bgzf::compress(&payload);
                let _ = read_csi(&compressed);
            }
        }
    }
}
