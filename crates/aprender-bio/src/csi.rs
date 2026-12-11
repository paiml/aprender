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
//! `[beg, end)`" by computing the query's `min_off` starting at the leaf bin covering
//! `beg`, walking left across preceding siblings within the same parent (`bin - 1` down
//! to `(parent << 3) + 1`), and ascending to `parent = (bin - 1) >> 3` up to the root
//! bin `0` until a present bin is found (per CSIv1 §2), pruning chunks with
//! `end <= min_off`, and sorting and merging the rest.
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
pub(crate) fn level_base(level: u32) -> u64 {
    ((1_u64 << (3 * level)) - 1) / 7
}

/// Refuses a geometry outside `min_shift` in `1..=59`, `depth` in `1..=10`, and
/// `min_shift + 3 * depth <= 62`.
pub(crate) fn validate_geometry(min_shift: u8, depth: u8) -> Result<(), CsiError> {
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
pub(crate) fn bin_id(v: u64) -> u32 {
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

/// Computes the query-level minimum virtual offset for `[beg, ..)` per CSIv1 §2:
/// starts at the leaf bin covering `beg`, walks left across preceding siblings within
/// the same parent (`bin - 1` down to `(parent << 3) + 1`), and ascends to
/// `parent = (bin - 1) >> 3` up to the root bin `0`. Returns the `loffset` of the
/// first present bin encountered, or `VirtualOffset(0)` if none is present.
fn min_offset_for_beg(bins: &[CsiBin], beg: u64, min_shift: u8, depth: u8) -> VirtualOffset {
    let mut bin = bin_id(level_base(u32::from(depth)) + (beg >> u32::from(min_shift)));
    loop {
        if let Some(found) = bins.iter().find(|b| b.id == bin) {
            return found.loffset;
        }
        if bin == 0 {
            return VirtualOffset(0);
        }
        let parent = (bin - 1) >> 3;
        let first_sibling = (parent << 3) + 1;
        bin = if bin > first_sibling { bin - 1 } else { parent };
    }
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
    /// A query starts at or past the index span `2^(min_shift + 3 * depth)`.
    BegOutOfRange {
        /// The requested begin coordinate.
        beg: u64,
        /// The first coordinate the index cannot address.
        span: u64,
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
            Self::BegOutOfRange { .. } => "BIO_ERR_CSI_BEG_RANGE",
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
            Self::BegOutOfRange { beg, span } => {
                write!(f, "{code}: begin {beg} is at or past the index span {span}")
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
    /// `min_off` follows CSIv1 §2: starting at the leaf bin covering `beg`, it walks
    /// left across preceding siblings within the same parent (`bin - 1` down to
    /// `(parent << 3) + 1`) and ascends to `parent = (bin - 1) >> 3` up to root bin `0`,
    /// taking the `loffset` of the first present bin (where `loffset` is the lowest
    /// virtual offset of any record overlapping that bin). Chunks with `end <= min_off`
    /// are pruned, and the remaining chunks are sorted by `(begin, end)` and merged
    /// where they overlap or touch, yielding strictly ordered, disjoint chunks
    /// independent of stored bin or chunk order. An in-range empty range (`beg >= end`,
    /// with `beg` below the span) yields no chunks.
    ///
    /// # Errors
    ///
    /// Returns [`CsiError::RefOutOfRange`] when `ref_id` names no reference,
    /// [`CsiError::BegOutOfRange`] when `beg` is at or past `2^(min_shift + 3 * depth)`
    /// (checked before `beg >= end`, so this holds even for an empty range), and the
    /// geometry errors of [`write_csi`] when the index's `min_shift`/`depth` are invalid.
    pub fn query_chunks(&self, ref_id: usize, beg: u64, end: u64) -> Result<Vec<Chunk>, CsiError> {
        let index = self.refs.get(ref_id).ok_or(CsiError::RefOutOfRange {
            ref_id,
            n_refs: self.refs.len(),
        })?;
        validate_geometry(self.min_shift, self.depth)?;
        let span = 1_u64 << (u32::from(self.min_shift) + 3 * u32::from(self.depth));
        if beg >= span {
            return Err(CsiError::BegOutOfRange { beg, span });
        }
        if beg >= end {
            return Ok(Vec::new());
        }
        let min_off = min_offset_for_beg(&index.bins, beg, self.min_shift, self.depth);
        let mut chunks: Vec<Chunk> = index
            .bins
            .iter()
            .filter(|bin| bin_overlaps(bin.id, beg, end, self.min_shift, self.depth))
            .flat_map(|bin| bin.chunks.iter().copied().filter(move |c| c.end > min_off))
            .collect();
        chunks.sort_unstable_by_key(|c| (c.begin, c.end));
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

    #[test]
    fn query_refuses_begin_at_or_past_the_index_span() {
        // min_shift 14, depth 5: span 2^29.
        let span = 1_u64 << 29;
        assert_eq!(
            err(query_csi().query_chunks(0, span, span + 10)),
            CsiError::BegOutOfRange { beg: span, span }
        );
        assert_eq!(
            err(query_csi().query_chunks(0, u64::MAX, u64::MAX)),
            CsiError::BegOutOfRange {
                beg: u64::MAX,
                span
            }
        );
        assert!(query_csi().query_chunks(0, span - 1, span).is_ok());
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

    /// A coordinate-sorted record `[start, end)` at virtual offsets `[voff_beg, voff_end)`.
    #[derive(Debug, Clone, Copy)]
    struct SynthRecord {
        start: u64,
        end: u64,
        voff_beg: u64,
        voff_end: u64,
    }

    /// CSIv1 `reg2bin`: smallest bin completely containing `[beg, end)` (`beg < end <= span`).
    fn reg2bin(beg: u64, end: u64, min_shift: u8, depth: u8) -> u32 {
        let last = end - 1;
        for level in (1..=u32::from(depth)).rev() {
            let shift = u32::from(min_shift) + 3 * (u32::from(depth) - level);
            if (beg >> shift) == (last >> shift) {
                return bin_id(level_base(level) + (beg >> shift));
            }
        }
        0
    }

    /// Genomic span `[start, end)` covered by regular bin `id`.
    fn bin_span(id: u32, min_shift: u8, depth: u8) -> (u64, u64) {
        let top = u32::from(min_shift) + 3 * u32::from(depth);
        let id = u64::from(id);
        for level in 0..=u32::from(depth) {
            let base = level_base(level);
            let count = 1_u64 << (3 * level);
            if id >= base && id - base < count {
                let shift = top - 3 * level;
                let start = (id - base) << shift;
                return (start, start + (1_u64 << shift));
            }
        }
        panic!("bin id {id} out of range for depth {depth}");
    }

    /// Verifies synthetic records are valid, non-empty, and coordinate/offset sorted.
    fn assert_sorted_records(records: &[SynthRecord], span: u64) {
        for (i, r) in records.iter().enumerate() {
            assert!(r.start < r.end && r.end <= span, "bad coords at record {i}");
            assert!(r.voff_beg < r.voff_end, "bad voffs at record {i}");
            if let Some(prev) = i.checked_sub(1).and_then(|p| records.get(p)) {
                assert!(
                    prev.start <= r.start,
                    "records not coordinate-sorted at {i}"
                );
                assert!(prev.voff_end <= r.voff_beg, "voffs overlap/reversed at {i}");
            }
        }
    }

    /// Builds a physically consistent single-reference CSIv1 index from coordinate-sorted
    /// records: assigns each record via `reg2bin`, coalesces touching chunks in each bin,
    /// computes each present bin's exact CSIv1 `loffset` as `min(voff_beg)` across all
    /// records overlapping that bin's genomic span, and populates pseudo-bin metadata.
    fn build_synthetic_csi(min_shift: u8, depth: u8, records: &[SynthRecord]) -> Csi {
        use std::collections::BTreeMap;

        let span = 1_u64 << (u32::from(min_shift) + 3 * u32::from(depth));
        assert_sorted_records(records, span);
        let mut by_bin: BTreeMap<u32, Vec<Chunk>> = BTreeMap::new();
        for r in records {
            let id = reg2bin(r.start, r.end, min_shift, depth);
            let chunks = by_bin.entry(id).or_default();
            let next = chunk(r.voff_beg, r.voff_end);
            match chunks.last_mut() {
                Some(last) if last.end == next.begin => last.end = next.end,
                _ => chunks.push(next),
            }
        }
        let bins = by_bin
            .into_iter()
            .map(|(id, chunks)| {
                let (bin_start, bin_end) = bin_span(id, min_shift, depth);
                let loffset = records
                    .iter()
                    .filter(|r| r.start < bin_end && bin_start < r.end)
                    .map(|r| r.voff_beg)
                    .min()
                    .unwrap_or(0);
                bin(id, loffset, chunks)
            })
            .collect();
        let metadata = records
            .first()
            .zip(records.last())
            .map(|(first, last)| RefMetadata {
                ref_beg: vo(first.voff_beg),
                ref_end: vo(last.voff_end),
                n_mapped: u64::try_from(records.len()).unwrap_or(u64::MAX),
                n_unmapped: 0,
            });
        Csi {
            min_shift,
            depth,
            aux: Vec::new(),
            refs: vec![CsiRefIndex { bins, metadata }],
            n_no_coor: None,
        }
    }

    /// Clones `csi` and reverses bin order and per-bin chunk order to test order invariance.
    fn reverse_bins_and_chunks(csi: &Csi) -> Csi {
        let mut reversed = csi.clone();
        for r in &mut reversed.refs {
            r.bins.reverse();
            for b in &mut r.bins {
                b.chunks.reverse();
            }
        }
        reversed
    }

    /// Verifies returned chunks are well-ordered, disjoint, and non-touching.
    fn assert_chunks_sorted_disjoint(chunks: &[Chunk]) {
        for c in chunks {
            assert!(c.begin <= c.end, "chunk begin > end: {c:?}");
        }
        for pair in chunks.windows(2) {
            assert!(
                pair[0].end < pair[1].begin,
                "chunks not strictly sorted/merged: {pair:?}"
            );
        }
    }

    /// Queries `[beg, end)` against `csi`, verifies zero false negatives against the
    /// brute-force record overlap oracle, verifies `min_off` soundness and pruning,
    /// verifies order invariance under reversed bin/chunk storage, and returns the chunks.
    fn assert_query_matches_oracle(
        csi: &Csi,
        records: &[SynthRecord],
        beg: u64,
        end: u64,
    ) -> Vec<Chunk> {
        let span = 1_u64 << (u32::from(csi.min_shift) + 3 * u32::from(csi.depth));
        if beg >= span {
            assert!(matches!(
                err(csi.query_chunks(0, beg, end)),
                CsiError::BegOutOfRange { .. }
            ));
            return Vec::new();
        }
        let chunks = ok(csi.query_chunks(0, beg, end));
        assert_chunks_sorted_disjoint(&chunks);
        assert_eq!(
            ok(reverse_bins_and_chunks(csi).query_chunks(0, beg, end)),
            chunks,
            "query_chunks must be independent of stored bin/chunk order"
        );
        if beg >= end {
            assert!(chunks.is_empty());
            return chunks;
        }
        let min_off = min_offset_for_beg(&csi.refs[0].bins, beg, csi.min_shift, csi.depth);
        for c in &chunks {
            assert!(
                c.end > min_off,
                "chunk {c:?} should have been pruned by {min_off:?}"
            );
        }
        for r in records {
            if r.start < end && beg < r.end {
                assert!(
                    min_off <= vo(r.voff_beg),
                    "unsound min_off {min_off:?} > record {r:?} for [{beg}, {end})"
                );
                let covered = chunks
                    .iter()
                    .any(|c| c.begin <= vo(r.voff_beg) && vo(r.voff_end) <= c.end);
                assert!(
                    covered,
                    "false negative: record {r:?} overlapping [{beg}, {end}) missing from {chunks:?}"
                );
            }
        }
        chunks
    }

    #[test]
    fn query_preserves_spanning_ancestors_walks_siblings_and_sorts_unsorted_bins() {
        // Physically consistent CSIv1 (min_shift=14, depth=5) index built from exact
        // coordinate-sorted records:
        // - Record A: [0, HALF + 100)              at 0x010..0x040 -> root bin 0 (crosses 2^26).
        // - Record B: [HALF + 100, HALF + 16_000)  at 0x100..0x140 -> leaf 8777 (loffset=0x010).
        // - Record C: [HALF + 16_384, HALF + 20_000) at 0x150..0x190 -> leaf 8778 (loffset=0x150).
        // - Record D: [HALF + 32_768, HALF + 35_000) at 0x200..0x240 -> leaf 8779 (loffset=0x200).
        // - Record E: [HALF + 40_000, HALF + 200_000) at 0x250..0x300 -> level-3 bin 137 (loffset=0x010).
        // - Record F: [HALF + 45_000, 2*HALF + 100) at 0x310..0x380 -> root bin 0 (crosses 2^27).
        const HALF: u64 = 1 << 26;
        let records = [
            SynthRecord {
                start: 0,
                end: HALF + 100,
                voff_beg: 0x010,
                voff_end: 0x040,
            },
            SynthRecord {
                start: HALF + 100,
                end: HALF + 16_000,
                voff_beg: 0x100,
                voff_end: 0x140,
            },
            SynthRecord {
                start: HALF + 16_384,
                end: HALF + 20_000,
                voff_beg: 0x150,
                voff_end: 0x190,
            },
            SynthRecord {
                start: HALF + 32_768,
                end: HALF + 35_000,
                voff_beg: 0x200,
                voff_end: 0x240,
            },
            SynthRecord {
                start: HALF + 40_000,
                end: HALF + 200_000,
                voff_beg: 0x250,
                voff_end: 0x300,
            },
            SynthRecord {
                start: HALF + 45_000,
                end: 2 * HALF + 100,
                voff_beg: 0x310,
                voff_end: 0x380,
            },
        ];
        let csi = build_synthetic_csi(14, 5, &records);
        // Round-trip preserves bins, exact loffsets, and pseudo-bin RefMetadata.
        assert_eq!(ok(read_csi(&ok(write_csi(&csi)))), csi);
        assert!(csi.refs[0].metadata.is_some());
        let present_ids: Vec<u32> = csi.refs[0].bins.iter().map(|b| b.id).collect();
        assert_eq!(present_ids, vec![0, 137, 8777, 8778, 8779]);

        // (1) Spanning ancestor preserved: leaf 8777 has loffset 0x010 (Record A overlaps it),
        //     so Record A (0x010..0x040) in root bin 0 is kept.
        assert_eq!(
            assert_query_matches_oracle(&csi, &records, HALF, HALF + 100),
            vec![
                chunk(0x010, 0x040),
                chunk(0x100, 0x140),
                chunk(0x250, 0x300),
                chunk(0x310, 0x380),
            ]
        );
        // (2) Present leaf 8778 (loffset 0x150) prunes strictly earlier Record A (0x010..0x040).
        assert_eq!(
            assert_query_matches_oracle(&csi, &records, HALF + 16_384, HALF + 20_000),
            vec![
                chunk(0x150, 0x190),
                chunk(0x250, 0x300),
                chunk(0x310, 0x380),
            ]
        );
        // (3) Absent leaf 8780: sibling walk steps left 8780 -> 8779 (loffset 0x200),
        //     pruning Record A (0x010..0x040) even though ancestor bin 137 has loffset 0x010.
        assert_eq!(
            assert_query_matches_oracle(&csi, &records, HALF + 49_152, HALF + 60_000),
            vec![chunk(0x250, 0x300), chunk(0x310, 0x380)]
        );
        // (4) Querying past the index span (2^29) returns empty.
        assert!(assert_query_matches_oracle(&csi, &records, 1 << 29, (1 << 29) + 100).is_empty());
        assert!(reg2bins(1 << 29, (1 << 29) + 100, 14, 5).is_empty());
    }

    #[test]
    fn query_sibling_walk_ascends_parent_and_steps_to_interior_sibling() {
        // min_shift=3 (leaf size 8), depth=2 (level-1 size 64, span 512):
        // - R0: [0, 65)    at 0x010..0x040 -> root bin 0 (crosses 64; does not touch bin 3).
        // - R1: [128, 140) at 0x100..0x140 -> level-1 bin 3 [128, 192), loffset=0x100.
        // - R2: [200, 260) at 0x200..0x240 -> root bin 0 (crosses 256).
        let records = [
            SynthRecord {
                start: 0,
                end: 65,
                voff_beg: 0x010,
                voff_end: 0x040,
            },
            SynthRecord {
                start: 128,
                end: 140,
                voff_beg: 0x100,
                voff_end: 0x140,
            },
            SynthRecord {
                start: 200,
                end: 260,
                voff_beg: 0x200,
                voff_end: 0x240,
            },
        ];
        let csi = build_synthetic_csi(3, 2, &records);
        let present_ids: Vec<u32> = csi.refs[0].bins.iter().map(|b| b.id).collect();
        assert_eq!(present_ids, vec![0, 3]);
        // Query [200, 220) starts in absent leaf 34 (child of absent bin 4):
        // walk is 34 -> 33 -> ascend to 4 -> interior sibling 3 (loffset 0x100),
        // pruning R0 (0x010..0x040) while keeping R2 (0x200..0x240).
        assert_eq!(min_offset_for_beg(&csi.refs[0].bins, 200, 3, 2), vo(0x100));
        assert_eq!(
            assert_query_matches_oracle(&csi, &records, 200, 220),
            vec![chunk(0x200, 0x240)]
        );
        // Empty reference (root bin 0 absent) returns VirtualOffset(0) and empty chunks.
        let empty = build_synthetic_csi(3, 2, &[]);
        assert_eq!(min_offset_for_beg(&empty.refs[0].bins, 200, 3, 2), vo(0));
        assert!(assert_query_matches_oracle(&empty, &[], 200, 220).is_empty());
    }

    #[test]
    fn max_span_boundary_min_shift_32_depth_10_round_trip_reg2bins_and_query() {
        const SPAN: u64 = 1_u64 << 62;
        const LEAF: u64 = 1_u64 << 32;
        assert_eq!(bin_limit(10), 1_227_133_513);
        assert_eq!(pseudo_bin(10), 1_227_133_514);
        assert_eq!(
            reg2bins(0, 1, 32, 10),
            vec![
                0,
                1,
                9,
                73,
                585,
                4_681,
                37_449,
                299_593,
                2_396_745,
                19_173_961,
                153_391_689,
            ]
        );
        let top_end_bins = vec![
            0,
            8,
            72,
            584,
            4_680,
            37_448,
            299_592,
            2_396_744,
            19_173_960,
            153_391_688,
            1_227_133_512,
        ];
        assert_eq!(reg2bins(SPAN - 1, SPAN, 32, 10), top_end_bins);
        assert_eq!(reg2bins(SPAN - 1, u64::MAX, 32, 10), top_end_bins);
        assert!(reg2bins(SPAN, SPAN + 1, 32, 10).is_empty());

        let records = [
            SynthRecord {
                start: 0,
                end: (1_u64 << 61) + 10,
                voff_beg: 0x010,
                voff_end: 0x040,
            },
            SynthRecord {
                start: SPAN - 3 * LEAF,
                end: SPAN - 2 * LEAF,
                voff_beg: 0x100,
                voff_end: 0x140,
            },
            SynthRecord {
                start: SPAN - 2 * LEAF,
                end: SPAN - LEAF,
                voff_beg: 0x200,
                voff_end: 0x240,
            },
            SynthRecord {
                start: SPAN - 2 * LEAF + 100,
                end: SPAN,
                voff_beg: 0x250,
                voff_end: 0x290,
            },
        ];
        let mut csi = build_synthetic_csi(32, 10, &records);
        csi.aux = b"span62-d10".to_vec();
        csi.n_no_coor = Some(99);
        let bytes = ok(write_csi(&csi));
        let back = ok(read_csi(&bytes));
        assert_eq!(back, csi);

        assert_eq!(
            assert_query_matches_oracle(&back, &records, 0, 100),
            vec![chunk(0x010, 0x040)]
        );
        // Last leaf 1_227_133_512 is absent; sibling walk hits 1_227_133_511 (loffset 0x200),
        // pruning the early root chunk 0x010..0x040 while keeping level-9 record 0x250..0x290.
        assert_eq!(
            assert_query_matches_oracle(&back, &records, SPAN - 10, SPAN),
            vec![chunk(0x250, 0x290)]
        );
        assert_eq!(
            assert_query_matches_oracle(&back, &records, SPAN - 3 * LEAF, SPAN - 2 * LEAF),
            vec![chunk(0x100, 0x140), chunk(0x250, 0x290)]
        );
        assert!(assert_query_matches_oracle(&back, &records, SPAN, SPAN + 1).is_empty());
    }

    #[test]
    fn max_span_boundary_min_shift_59_depth_1_round_trip_reg2bins_and_query() {
        const SPAN: u64 = 1_u64 << 62;
        const LEAF: u64 = 1_u64 << 59;
        assert_eq!(bin_limit(1), 9);
        assert_eq!(pseudo_bin(1), 10);
        assert_eq!(reg2bins(0, 1, 59, 1), vec![0, 1]);
        assert_eq!(reg2bins(LEAF - 1, LEAF + 1, 59, 1), vec![0, 1, 2]);
        assert_eq!(reg2bins(SPAN - 1, SPAN, 59, 1), vec![0, 8]);
        assert_eq!(reg2bins(SPAN - 1, u64::MAX, 59, 1), vec![0, 8]);
        assert_eq!(reg2bins(0, SPAN, 59, 1), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(reg2bins(SPAN, SPAN + 1, 59, 1).is_empty());

        let records = [
            SynthRecord {
                start: 0,
                end: LEAF + 10,
                voff_beg: 0x010,
                voff_end: 0x040,
            },
            SynthRecord {
                start: 2 * LEAF,
                end: 3 * LEAF - 10,
                voff_beg: 0x100,
                voff_end: 0x140,
            },
            SynthRecord {
                start: 5 * LEAF,
                end: 6 * LEAF,
                voff_beg: 0x200,
                voff_end: 0x240,
            },
            SynthRecord {
                start: 6 * LEAF + 10,
                end: SPAN,
                voff_beg: 0x250,
                voff_end: 0x300,
            },
        ];
        let mut csi = build_synthetic_csi(59, 1, &records);
        csi.aux = b"span62-d1".to_vec();
        csi.n_no_coor = Some(42);
        let bytes = ok(write_csi(&csi));
        let back = ok(read_csi(&bytes));
        assert_eq!(back, csi);

        assert_eq!(
            assert_query_matches_oracle(&back, &records, 0, 100),
            vec![chunk(0x010, 0x040), chunk(0x250, 0x300)]
        );
        assert_eq!(
            assert_query_matches_oracle(&back, &records, 2 * LEAF, 2 * LEAF + 100),
            vec![chunk(0x100, 0x140), chunk(0x250, 0x300)]
        );
        // Absent leaf 8 walks 8 -> 7 -> 6 (loffset 0x200), pruning 0x010..0x040.
        assert_eq!(
            assert_query_matches_oracle(&back, &records, 7 * LEAF, SPAN),
            vec![chunk(0x250, 0x300)]
        );
        assert!(assert_query_matches_oracle(&back, &records, SPAN, SPAN + 1).is_empty());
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
        let variants: [(CsiError, &str, bool); 16] = [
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
            (
                CsiError::BegOutOfRange {
                    beg: 1 << 29,
                    span: 1 << 29,
                },
                "BIO_ERR_CSI_BEG_RANGE",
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

        fn arb_geometry() -> impl Strategy<Value = (u8, u8)> {
            (1_u8..=10_u8).prop_flat_map(|depth| {
                let max_shift = (62 - 3 * depth).min(59);
                (1_u8..=max_shift, Just(depth))
            })
        }

        fn arb_chunk() -> impl Strategy<Value = Chunk> {
            (any::<u64>(), any::<u64>()).prop_map(|(a, b)| Chunk {
                begin: VirtualOffset(a.min(b)),
                end: VirtualOffset(a.max(b)),
            })
        }

        fn arb_metadata() -> impl Strategy<Value = RefMetadata> {
            (any::<u64>(), any::<u64>(), any::<u64>(), any::<u64>()).prop_map(
                |(a, b, n_mapped, n_unmapped)| RefMetadata {
                    ref_beg: VirtualOffset(a.min(b)),
                    ref_end: VirtualOffset(a.max(b)),
                    n_mapped,
                    n_unmapped,
                },
            )
        }

        fn arb_ref_index(depth: u8) -> impl Strategy<Value = CsiRefIndex> {
            let limit = bin_limit(depth);
            let raw_bin = (
                0..limit,
                any::<u64>(),
                proptest::collection::vec(arb_chunk(), 0..6),
            );
            (
                proptest::collection::vec(raw_bin, 0..8),
                proptest::option::of(arb_metadata()),
            )
                .prop_map(|(raw_bins, metadata)| {
                    let mut seen = BTreeSet::new();
                    let bins = raw_bins
                        .into_iter()
                        .filter(|(id, _, _)| seen.insert(*id))
                        .map(|(id, loff, chunks)| CsiBin {
                            id,
                            loffset: VirtualOffset(loff),
                            chunks,
                        })
                        .collect();
                    CsiRefIndex { bins, metadata }
                })
        }

        fn arb_csi() -> impl Strategy<Value = Csi> {
            arb_geometry().prop_flat_map(|(min_shift, depth)| {
                (
                    Just(min_shift),
                    Just(depth),
                    proptest::collection::vec(any::<u8>(), 0..64),
                    proptest::collection::vec(arb_ref_index(depth), 0..4),
                    proptest::option::of(any::<u64>()),
                )
                    .prop_map(|(min_shift, depth, aux, refs, n_no_coor)| Csi {
                        min_shift,
                        depth,
                        aux,
                        refs,
                        n_no_coor,
                    })
            })
        }

        fn scale_to_span(raw: u16, limit: u64) -> u64 {
            if limit <= 1 {
                return 0;
            }
            let scaled = (u128::from(raw) * u128::from(limit)) >> 16;
            u64::try_from(scaled).unwrap_or(0)
        }

        fn build_oracle_records(
            base: u64,
            cluster: u64,
            span: u64,
            raw_records: Vec<(u16, u16, bool)>,
            root_spanner_end: Option<u64>,
        ) -> Vec<SynthRecord> {
            let mut intervals: Vec<(u64, u64, bool)> = raw_records
                .into_iter()
                .map(|(start_raw, len_raw, touching)| {
                    let start = base + scale_to_span(start_raw, cluster);
                    let avail = span - start;
                    let len = scale_to_span(len_raw, cluster.min(avail)) + 1;
                    (start, start + len, touching)
                })
                .collect();
            if let Some(end) = root_spanner_end {
                intervals.push((0, end, false));
            }
            intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
            let mut records = Vec::with_capacity(intervals.len());
            let mut cursor: u64 = 0x10;
            for (start, end, touching) in intervals {
                let voff_beg = cursor;
                let voff_end = voff_beg + 0x20;
                records.push(SynthRecord {
                    start,
                    end,
                    voff_beg,
                    voff_end,
                });
                cursor = if touching { voff_end } else { voff_end + 0x10 };
            }
            records
        }

        #[derive(Debug)]
        struct OracleCase {
            min_shift: u8,
            depth: u8,
            records: Vec<SynthRecord>,
            q_beg: u64,
            q_end: u64,
        }

        fn arb_oracle_case() -> impl Strategy<Value = OracleCase> {
            (
                arb_geometry(),
                any::<u16>(),
                proptest::collection::vec((any::<u16>(), any::<u16>(), any::<bool>()), 0..20),
                any::<u16>(),
                any::<u16>(),
                any::<bool>(),
            )
                .prop_map(
                    |((min_shift, depth), anchor_raw, raw_records, qa_raw, qb_raw, spanner)| {
                        let top = u32::from(min_shift) + 3 * u32::from(depth);
                        let span = 1_u64 << top;
                        let leaf = 1_u64 << u32::from(min_shift);
                        let cluster = leaf.saturating_mul(64).min(span);
                        let max_base = span - cluster;
                        let base = if max_base == 0 {
                            0
                        } else {
                            scale_to_span(anchor_raw, max_base + 1)
                        };
                        let qa = base + scale_to_span(qa_raw, cluster);
                        let qb = base + scale_to_span(qb_raw, cluster);
                        let spanner_end = spanner.then_some(qb + 1);
                        let records =
                            build_oracle_records(base, cluster, span, raw_records, spanner_end);
                        OracleCase {
                            min_shift,
                            depth,
                            records,
                            q_beg: qa.min(qb),
                            q_end: qa.max(qb) + 1,
                        }
                    },
                )
        }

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

            #[test]
            fn write_csi_then_read_csi_round_trips(csi in arb_csi()) {
                let bytes = ok(write_csi(&csi));
                let decoded = ok(read_csi(&bytes));
                prop_assert_eq!(&decoded, &csi);
                prop_assert_eq!(ok(write_csi(&decoded)), bytes);
            }

            #[test]
            fn query_chunks_matches_brute_force_oracle(case in arb_oracle_case()) {
                let csi = build_synthetic_csi(case.min_shift, case.depth, &case.records);
                let round = ok(read_csi(&ok(write_csi(&csi))));
                prop_assert_eq!(&round, &csi);
                assert_query_matches_oracle(&round, &case.records, case.q_beg, case.q_end);
                assert_query_matches_oracle(&round, &case.records, case.q_beg, case.q_beg);
                let span = 1_u64 << (u32::from(case.min_shift) + 3 * u32::from(case.depth));
                assert_query_matches_oracle(&round, &case.records, span, span + 1);
            }
        }
    }
}
