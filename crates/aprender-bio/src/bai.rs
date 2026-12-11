//! BAI index read, deterministic write, and region query (SAMv1 §5.2, §5.3) (`BIO-BAI-001`).
//!
//! A BAI file is a flat little-endian index over a coordinate-sorted BAM. For each
//! reference it lists the *bins* (a fixed 6-level binning of `[0, 2^29)`), each bin
//! holding the BGZF virtual-offset *chunks* that contain its records, plus a *linear
//! index* giving, per 16 KiB window, the smallest virtual offset of any record that
//! overlaps that window. Bin `37450` is the pseudo-bin: it is lifted out into
//! [`RefIndex::metadata`] and never appears in [`RefIndex::bins`].
//!
//! [`read_bai`] validates magic, counts, chunk ordering (both regular bins and
//! pseudo-bin `37450`), pseudo-bin cardinality, and trailer length, returning a
//! typed error code on refusal. Regular bin IDs other than `37450` are preserved
//! as stored (standard BAI bins produced by [`reg2bins`] lie in `0..=37448`).
//! [`write_bai`] is a pure function of its input and writes the pseudo-bin after
//! the regular bins, so reading its output gives back the same [`Bai`].
//! [`Bai::query_chunks`] answers "which chunks may hold records overlapping
//! `[beg, end)`" with the standard `reg2bins` + linear-index pruning + chunk merge.
//!
//! Nothing here allocates on untrusted counts beyond what the input actually holds:
//! every count is followed by that many reads, and a short read is `Truncated`.

use std::collections::BTreeSet;
use std::fmt;

/// `BAI\1`.
const MAGIC: [u8; 4] = *b"BAI\x01";
/// Bin id of the pseudo-bin that carries per-reference mapping statistics.
const PSEUDO_BIN: u32 = 37_450;
/// Largest compressed block offset a virtual offset can hold: 48 bits.
const MAX_COFFSET: u64 = (1 << 48) - 1;
/// Largest `end` a region can reach: bins cover `[0, 2^29)` (SAMv1 §5.3).
pub(crate) const MAX_REGION_END: u32 = 1 << 29;
/// Bin level shifts and base ids, outermost level first (SAMv1 §5.3).
pub(crate) const BIN_LEVELS: [(u32, u32); 5] = [(26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)];

/// A BGZF virtual offset: the compressed block offset in the high 48 bits and the
/// uncompressed offset within that block in the low 16 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VirtualOffset(pub u64);

impl VirtualOffset {
    /// Packs a compressed block offset and an in-block offset, or `None` when the
    /// block offset needs more than 48 bits.
    #[must_use]
    pub fn new(coffset: u64, uoffset: u16) -> Option<Self> {
        (coffset <= MAX_COFFSET).then_some(Self((coffset << 16) | u64::from(uoffset)))
    }

    /// The compressed block offset (`v >> 16`).
    #[must_use]
    pub fn coffset(self) -> u64 {
        self.0 >> 16
    }

    /// The offset within the decompressed block (`v & 0xFFFF`).
    #[must_use]
    pub fn uoffset(self) -> u16 {
        let [lo, hi, ..] = self.0.to_le_bytes();
        u16::from_le_bytes([lo, hi])
    }
}

/// A half-open range of BAM records, `[begin, end)` in virtual-offset order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    /// Virtual offset of the first record in the chunk.
    pub begin: VirtualOffset,
    /// Virtual offset just past the last record in the chunk.
    pub end: VirtualOffset,
}

/// One bin of a reference: its id and the chunks that hold its records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bin {
    /// The bin id (standard BAI bins from [`reg2bins`] lie in `0..=37448`; `37450`
    /// is reserved for the pseudo-bin; other `u32` ids are preserved as stored).
    pub id: u32,
    /// The chunks in the order they are stored.
    pub chunks: Vec<Chunk>,
}

/// Per-reference statistics stored in the pseudo-bin 37450 (samtools convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefMetadata {
    /// Virtual offset of the first record on the reference.
    pub ref_beg: VirtualOffset,
    /// Virtual offset just past the last record on the reference.
    pub ref_end: VirtualOffset,
    /// Number of mapped records on the reference.
    pub n_mapped: u64,
    /// Number of unmapped records placed on the reference.
    pub n_unmapped: u64,
}

/// The index of one reference sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefIndex {
    /// The regular bins, in stored order (pseudo-bin excluded).
    pub bins: Vec<Bin>,
    /// The linear index: one virtual offset per 16 KiB window.
    pub intervals: Vec<VirtualOffset>,
    /// The pseudo-bin statistics, when the index carries them.
    pub metadata: Option<RefMetadata>,
}

/// A whole BAI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bai {
    /// One entry per reference sequence, in reference-id order.
    pub refs: Vec<RefIndex>,
    /// Count of reads with no coordinate (the optional trailing `u64`).
    pub n_no_coor: Option<u64>,
}

/// A refusal while reading, writing, or querying a BAI index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BaiError {
    /// The payload does not start with `BAI\1`.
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
    /// A chunk's begin virtual offset is after its end.
    ChunkOrder {
        /// The reference the chunk belongs to.
        ref_id: usize,
        /// The bin holding the chunk.
        bin: u32,
    },
    /// Pseudo-bin 37450 was malformed, duplicated, or used as a regular bin id.
    PseudoBin {
        /// The reference the pseudo-bin belongs to.
        ref_id: usize,
        /// The specific pseudo-bin violation.
        reason: PseudoBinReason,
    },
    /// A regular bin id appears more than once in one reference.
    DuplicateBin {
        /// The reference the bin belongs to.
        ref_id: usize,
        /// The duplicated bin id.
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
    /// A query starts at or past the largest addressable coordinate, `2^29`.
    BegOutOfRange {
        /// The requested begin coordinate.
        beg: u32,
        /// The first coordinate the index cannot address.
        max: u32,
    },
}

/// Reason why a pseudo-bin 37450 entry was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PseudoBinReason {
    /// A reference contained more than one pseudo-bin 37450 entry.
    Duplicate,
    /// A pseudo-bin 37450 entry did not carry the required 2 chunks.
    ChunkCount(usize),
    /// A regular bin on write carried the reserved id 37450.
    ReservedId,
}

impl BaiError {
    /// The stable error code, `BIO_ERR_BAI_*`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::BadMagic => "BIO_ERR_BAI_MAGIC",
            Self::Truncated { .. } => "BIO_ERR_BAI_TRUNCATED",
            Self::NegativeCount { .. } => "BIO_ERR_BAI_NEGATIVE_COUNT",
            Self::ChunkOrder { .. } => "BIO_ERR_BAI_CHUNK_ORDER",
            Self::PseudoBin { .. } => "BIO_ERR_BAI_PSEUDO_BIN",
            Self::DuplicateBin { .. } => "BIO_ERR_BAI_DUPLICATE_BIN",
            Self::TrailingBytes { .. } => "BIO_ERR_BAI_TRAILING_BYTES",
            Self::TooLarge { .. } => "BIO_ERR_BAI_TOO_LARGE",
            Self::RefOutOfRange { .. } => "BIO_ERR_BAI_REF_RANGE",
            Self::BegOutOfRange { .. } => "BIO_ERR_BAI_BEG_RANGE",
        }
    }
}

impl fmt::Display for BaiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::BadMagic => write!(f, "{code}: payload does not start with BAI\\1"),
            Self::Truncated { field } => write!(f, "{code}: {field} runs past the end of the index"),
            Self::NegativeCount { field, value } => write!(f, "{code}: {field} is negative ({value})"),
            Self::ChunkOrder { ref_id, bin } => write!(
                f,
                "{code}: reference {ref_id} bin {bin} has a chunk whose begin is after its end"
            ),
            Self::PseudoBin { ref_id, reason } => match reason {
                PseudoBinReason::Duplicate => write!(
                    f,
                    "{code}: reference {ref_id} contains duplicate pseudo-bin {PSEUDO_BIN}"
                ),
                PseudoBinReason::ChunkCount(n_chunk) => write!(
                    f,
                    "{code}: reference {ref_id} pseudo-bin {PSEUDO_BIN} requires 2 chunks, got {n_chunk}"
                ),
                PseudoBinReason::ReservedId => write!(
                    f,
                    "{code}: reference {ref_id} regular bin uses reserved pseudo-bin id {PSEUDO_BIN}"
                ),
            },
            Self::DuplicateBin { ref_id, bin } => {
                write!(f, "{code}: reference {ref_id} repeats bin {bin}")
            }
            Self::TrailingBytes { extra } => write!(f, "{code}: {extra} bytes follow the index"),
            Self::TooLarge { field } => write!(f, "{code}: {field} does not fit a 32-bit count"),
            Self::RefOutOfRange { ref_id, n_refs } => {
                write!(f, "{code}: reference {ref_id} out of range ({n_refs} references)")
            }
            Self::BegOutOfRange { beg, max } => {
                write!(f, "{code}: begin {beg} is at or past the addressable limit {max}")
            }
        }
    }
}

impl std::error::Error for BaiError {}

/// Bounds-checked little-endian reader over the index bytes.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Takes the next `n` bytes, or `Truncated` naming `field`.
    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], BaiError> {
        let slice = self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
            .ok_or(BaiError::Truncated { field })?;
        self.pos += n;
        Ok(slice)
    }

    /// Takes exactly `N` bytes as an array.
    fn array<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N], BaiError> {
        let slice = self.take(N, field)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, BaiError> {
        Ok(u32::from_le_bytes(self.array(field)?))
    }

    fn read_i32(&mut self, field: &'static str) -> Result<i32, BaiError> {
        Ok(i32::from_le_bytes(self.array(field)?))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64, BaiError> {
        Ok(u64::from_le_bytes(self.array(field)?))
    }

    /// Reads a 32-bit count that must not be negative.
    fn read_count(&mut self, field: &'static str) -> Result<usize, BaiError> {
        let value = self.read_i32(field)?;
        usize::try_from(value).map_err(|_| BaiError::NegativeCount { field, value })
    }

    /// Bytes not yet consumed.
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

/// Reads a BAI index from its raw bytes.
///
/// # Errors
///
/// Returns [`BaiError::BadMagic`] when the magic bytes do not match `BAI\x01`, [`BaiError::Truncated`] when
/// any field runs past the end, [`BaiError::NegativeCount`] for a negative count,
/// [`BaiError::ChunkOrder`] for a chunk with begin after end, [`BaiError::PseudoBin`]
/// for a malformed or duplicated pseudo-bin, [`BaiError::DuplicateBin`] for a regular bin
/// id repeated in one reference, and [`BaiError::TrailingBytes`] for bytes
/// after the optional `n_no_coor` field.
pub fn read_bai(bytes: &[u8]) -> Result<Bai, BaiError> {
    let mut cur = Cursor { bytes, pos: 0 };
    if cur.array::<4>("magic")? != MAGIC {
        return Err(BaiError::BadMagic);
    }
    let n_ref = cur.read_count("n_ref")?;
    let mut refs = Vec::new();
    for ref_id in 0..n_ref {
        refs.push(read_ref(&mut cur, ref_id)?);
    }
    let n_no_coor = read_trailer(&mut cur)?;
    Ok(Bai { refs, n_no_coor })
}

/// Reads one reference's bins and linear index.
fn read_ref(cur: &mut Cursor<'_>, ref_id: usize) -> Result<RefIndex, BaiError> {
    let n_bin = cur.read_count("n_bin")?;
    let mut bins = Vec::new();
    let mut seen_bins = BTreeSet::new();
    let mut metadata = None;
    for _ in 0..n_bin {
        let id = cur.read_u32("bin")?;
        let n_chunk = cur.read_count("n_chunk")?;
        if id == PSEUDO_BIN {
            if metadata.is_some() {
                return Err(BaiError::PseudoBin {
                    ref_id,
                    reason: PseudoBinReason::Duplicate,
                });
            }
            if n_chunk != 2 {
                return Err(BaiError::PseudoBin {
                    ref_id,
                    reason: PseudoBinReason::ChunkCount(n_chunk),
                });
            }
            metadata = Some(read_metadata(cur, ref_id)?);
        } else {
            if !seen_bins.insert(id) {
                return Err(BaiError::DuplicateBin { ref_id, bin: id });
            }
            let chunks = read_chunks(cur, ref_id, id, n_chunk)?;
            bins.push(Bin { id, chunks });
        }
    }
    let n_intv = cur.read_count("n_intv")?;
    let mut intervals = Vec::new();
    for _ in 0..n_intv {
        intervals.push(VirtualOffset(cur.read_u64("ioffset")?));
    }
    Ok(RefIndex {
        bins,
        intervals,
        metadata,
    })
}

/// Reads the body of pseudo-bin 37450: two chunk pairs of `u64`s.
fn read_metadata(cur: &mut Cursor<'_>, ref_id: usize) -> Result<RefMetadata, BaiError> {
    let ref_beg = VirtualOffset(cur.read_u64("pseudo_bin")?);
    let ref_end = VirtualOffset(cur.read_u64("pseudo_bin")?);
    if ref_beg > ref_end {
        return Err(BaiError::ChunkOrder {
            ref_id,
            bin: PSEUDO_BIN,
        });
    }
    let n_mapped = cur.read_u64("pseudo_bin")?;
    let n_unmapped = cur.read_u64("pseudo_bin")?;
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
) -> Result<Vec<Chunk>, BaiError> {
    let mut chunks = Vec::new();
    for _ in 0..n {
        let begin = VirtualOffset(cur.read_u64("chunk_beg")?);
        let end = VirtualOffset(cur.read_u64("chunk_end")?);
        if begin > end {
            return Err(BaiError::ChunkOrder { ref_id, bin });
        }
        chunks.push(Chunk { begin, end });
    }
    Ok(chunks)
}

/// Reads the optional trailing `n_no_coor`: absent (`None`), exactly 8 bytes, or an error.
fn read_trailer(cur: &mut Cursor<'_>) -> Result<Option<u64>, BaiError> {
    match cur.remaining() {
        0 => Ok(None),
        1..=8 => Ok(Some(cur.read_u64("n_no_coor")?)),
        extra => Err(BaiError::TrailingBytes { extra: extra - 8 }),
    }
}

/// Writes a BAI index. The output is a pure function of `bai`.
///
/// Each reference's pseudo-bin, if any, is written after its regular bins.
///
/// # Errors
///
/// Returns [`BaiError::TooLarge`] when a count exceeds `i32::MAX`,
/// [`BaiError::ChunkOrder`] for a chunk with begin after end, and
/// [`BaiError::PseudoBin`] when a regular bin carries id 37450.
pub fn write_bai(bai: &Bai) -> Result<Vec<u8>, BaiError> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    put_count(&mut out, bai.refs.len(), "n_ref")?;
    for (ref_id, index) in bai.refs.iter().enumerate() {
        write_ref(&mut out, ref_id, index)?;
    }
    if let Some(n) = bai.n_no_coor {
        out.extend_from_slice(&n.to_le_bytes());
    }
    Ok(out)
}

/// Appends a 32-bit count, refusing values that do not fit.
fn put_count(out: &mut Vec<u8>, n: usize, field: &'static str) -> Result<(), BaiError> {
    let value = i32::try_from(n).map_err(|_| BaiError::TooLarge { field })?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Appends one reference: regular bins, pseudo-bin, then the linear index.
fn write_ref(out: &mut Vec<u8>, ref_id: usize, index: &RefIndex) -> Result<(), BaiError> {
    let n_bin = index.bins.len() + usize::from(index.metadata.is_some());
    put_count(out, n_bin, "n_bin")?;
    for bin in &index.bins {
        if bin.id == PSEUDO_BIN {
            return Err(BaiError::PseudoBin {
                ref_id,
                reason: PseudoBinReason::ReservedId,
            });
        }
        out.extend_from_slice(&bin.id.to_le_bytes());
        put_count(out, bin.chunks.len(), "n_chunk")?;
        for chunk in &bin.chunks {
            if chunk.begin > chunk.end {
                return Err(BaiError::ChunkOrder {
                    ref_id,
                    bin: bin.id,
                });
            }
            out.extend_from_slice(&chunk.begin.0.to_le_bytes());
            out.extend_from_slice(&chunk.end.0.to_le_bytes());
        }
    }
    if let Some(m) = index.metadata {
        if m.ref_beg > m.ref_end {
            return Err(BaiError::ChunkOrder {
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

/// The bins that may hold records overlapping `[beg, end)` (SAMv1 §5.3, `reg2bins`).
///
/// Returns the ids in ascending order. An empty range (`beg >= end`) or a range
/// starting at or beyond `2^29` yields no bins. `end` is clamped to `2^29`.
#[must_use]
pub fn reg2bins(beg: u32, end: u32) -> Vec<u32> {
    if beg >= end || beg >= MAX_REGION_END {
        return Vec::new();
    }
    let last = end.min(MAX_REGION_END) - 1;
    let mut bins: Vec<u32> = vec![0];
    for (shift, base) in BIN_LEVELS {
        bins.extend((base + (beg >> shift))..=(base + (last >> shift)));
    }
    bins
}

/// The linear-index floor for a region starting at `beg`.
///
/// Mirrors SAMv1 §5.2 / htslib monotonic linear-index semantics: because BAM
/// alignments are coordinate-sorted, any alignment overlapping a 16 KiB window
/// past the end of `intervals` starts at or after the last recorded window's
/// minimum virtual offset, so clamping to the last entry prunes chunks ending
/// at or before that offset. An empty linear index prunes nothing (`VirtualOffset(0)`).
pub(crate) fn min_offset(intervals: &[VirtualOffset], beg: u32) -> VirtualOffset {
    let Some(last) = intervals.last().copied() else {
        return VirtualOffset(0);
    };
    let window = (beg >> 14) as usize;
    intervals.get(window).copied().unwrap_or(last)
}

/// Sorts chunks by begin and merges every pair that overlaps or touches.
pub(crate) fn merge_chunks(mut chunks: Vec<Chunk>) -> Vec<Chunk> {
    chunks.sort_unstable_by_key(|c| c.begin);
    let mut merged: Vec<Chunk> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        match merged.last_mut() {
            Some(last) if chunk.begin <= last.end => {
                last.end = last.end.max(chunk.end);
            }
            _ => merged.push(chunk),
        }
    }
    merged
}

impl Bai {
    /// The chunks that may hold records overlapping `[beg, end)` on reference `ref_id`.
    ///
    /// Bins come from [`reg2bins`]; chunks ending at or before the linear-index floor
    /// are dropped; the rest are sorted and merged where they overlap or touch.
    ///
    /// # Errors
    ///
    /// Returns [`BaiError::RefOutOfRange`] when `ref_id` names no reference, and
    /// [`BaiError::BegOutOfRange`] when `beg` is at or past `2^29`, the last coordinate
    /// the bins address. The `beg` check runs first, so an out-of-range `beg` is an error
    /// even when the range is empty. An in-range empty range (`beg >= end`) is `Ok` with
    /// no chunks.
    pub fn query_chunks(&self, ref_id: usize, beg: u32, end: u32) -> Result<Vec<Chunk>, BaiError> {
        let index = self.refs.get(ref_id).ok_or(BaiError::RefOutOfRange {
            ref_id,
            n_refs: self.refs.len(),
        })?;
        if beg >= MAX_REGION_END {
            return Err(BaiError::BegOutOfRange {
                beg,
                max: MAX_REGION_END,
            });
        }
        if beg >= end {
            return Ok(Vec::new());
        }
        let floor = min_offset(&index.intervals, beg);
        let wanted = reg2bins(beg, end);
        let mut chunks = Vec::new();
        for bin in &index.bins {
            if wanted.binary_search(&bin.id).is_ok() {
                chunks.extend(bin.chunks.iter().copied().filter(|c| c.end > floor));
            }
        }
        Ok(merge_chunks(chunks))
    }
}

/// Round-trip, region-query, and refusal tests.
#[cfg(test)]
mod tests {
    use super::*;

    fn ok<T, E: fmt::Debug>(r: Result<T, E>) -> T {
        r.expect("expected Ok")
    }

    fn err<T: fmt::Debug, E>(r: Result<T, E>) -> E {
        r.expect_err("expected Err")
    }

    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    #[test]
    fn query_refuses_begin_at_or_past_the_addressable_limit() {
        let bai = sample_bai();
        assert_eq!(
            err(bai.query_chunks(0, MAX_REGION_END, MAX_REGION_END + 100)),
            BaiError::BegOutOfRange {
                beg: MAX_REGION_END,
                max: MAX_REGION_END
            }
        );
        assert_eq!(
            err(bai.query_chunks(0, u32::MAX, u32::MAX)),
            BaiError::BegOutOfRange {
                beg: u32::MAX,
                max: MAX_REGION_END
            }
        );
        // The last addressable base still answers.
        assert!(bai
            .query_chunks(0, MAX_REGION_END - 1, MAX_REGION_END)
            .is_ok());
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

    fn sample_bai() -> Bai {
        Bai {
            refs: vec![
                RefIndex {
                    bins: vec![Bin {
                        id: 4681,
                        chunks: vec![chunk(0x10, 0x90)],
                    }],
                    intervals: vec![vo(0x10), vo(0x50)],
                    metadata: Some(RefMetadata {
                        ref_beg: vo(0x10),
                        ref_end: vo(0x90),
                        n_mapped: 12,
                        n_unmapped: 3,
                    }),
                },
                RefIndex {
                    bins: Vec::new(),
                    intervals: Vec::new(),
                    metadata: None,
                },
            ],
            n_no_coor: Some(7),
        }
    }

    fn one_ref_query_index(bins: Vec<Bin>, intervals: Vec<VirtualOffset>) -> Bai {
        Bai {
            refs: vec![RefIndex {
                bins,
                intervals,
                metadata: None,
            }],
            n_no_coor: None,
        }
    }

    #[test]
    fn virtual_offset_packs_and_unpacks() {
        let v = ok_opt(VirtualOffset::new(0x1234, 0xABCD));
        assert_eq!(v.coffset(), 0x1234);
        assert_eq!(v.uoffset(), 0xABCD);
        assert_eq!(v.0, (0x1234 << 16) | 0xABCD);
        let mut set = std::collections::HashSet::new();
        set.insert(v);
        assert!(set.contains(&VirtualOffset((0x1234 << 16) | 0xABCD)));
    }

    #[test]
    fn virtual_offset_rejects_48_bit_overflow() {
        assert!(VirtualOffset::new(MAX_COFFSET, 0).is_some());
        assert!(VirtualOffset::new(MAX_COFFSET + 1, 0).is_none());
    }

    fn ok_opt(v: Option<VirtualOffset>) -> VirtualOffset {
        v.expect("expected Some")
    }

    #[test]
    fn empty_index_round_trips() {
        let bai = Bai {
            refs: Vec::new(),
            n_no_coor: None,
        };
        let bytes = ok(write_bai(&bai));
        assert_eq!(bytes, cat(&[b"BAI\x01", &0_i32.to_le_bytes()]));
        assert_eq!(ok(read_bai(&bytes)), bai);
    }

    #[test]
    fn multi_ref_round_trip_with_pseudo_bin_and_n_no_coor() {
        let bai = sample_bai();
        let bytes = ok(write_bai(&bai));
        let back = ok(read_bai(&bytes));
        assert_eq!(back, bai);
        assert_eq!(
            back.refs[0].bins.len(),
            1,
            "pseudo-bin is not a regular bin"
        );
        assert_eq!(back.refs[0].metadata, bai.refs[0].metadata);
        assert_eq!(back.n_no_coor, Some(7));
        assert_eq!(ok(write_bai(&back)), bytes, "writer is deterministic");
    }

    #[test]
    fn round_trip_without_trailer_gives_none() {
        let mut bai = sample_bai();
        bai.n_no_coor = None;
        let bytes = ok(write_bai(&bai));
        assert_eq!(ok(read_bai(&bytes)).n_no_coor, None);
    }

    #[test]
    fn reg2bins_zero_to_one() {
        assert_eq!(reg2bins(0, 1), vec![0, 1, 9, 73, 585, 4681]);
    }

    #[test]
    fn reg2bins_16384_to_32768() {
        assert_eq!(reg2bins(16384, 32768), vec![0, 1, 9, 73, 585, 4682]);
    }

    #[test]
    fn reg2bins_full_range() {
        let bins = reg2bins(0, u32::MAX);
        assert_eq!(bins.len(), 37_449);
        assert_eq!(bins.first(), Some(&0));
        assert_eq!(bins.last(), Some(&37_448));
    }

    #[test]
    fn reg2bins_empty_range_is_empty() {
        assert!(reg2bins(10, 10).is_empty());
        assert!(reg2bins(10, 5).is_empty());
    }

    #[test]
    fn query_prunes_by_linear_index_and_merges() {
        let bai = one_ref_query_index(
            vec![
                Bin {
                    id: 0,
                    chunks: vec![chunk(10, 20), chunk(25, 30)],
                },
                Bin {
                    id: 4681,
                    chunks: vec![chunk(5, 12), chunk(14, 18)],
                },
            ],
            vec![vo(15), vo(40)],
        );
        let got = ok(bai.query_chunks(0, 0, 16384));
        assert_eq!(got, vec![chunk(10, 20), chunk(25, 30)]);
    }

    #[test]
    fn query_uses_the_window_of_the_region_start() {
        // Window 1 starts at 16_384 with floor 40:
        // - disjoint chunk (8, 12) has end < 40 and MUST be pruned;
        // - boundary chunk (30, 40) has end == floor (40) and MUST be pruned (`c.end > floor`);
        // - (35, 50) and (60, 70) both end > 40 and survive.
        let bai = one_ref_query_index(
            vec![Bin {
                id: 4682,
                chunks: vec![chunk(8, 12), chunk(30, 40), chunk(35, 50), chunk(60, 70)],
            }],
            vec![vo(5), vo(40)],
        );
        let got = ok(bai.query_chunks(0, 16384, 20000));
        assert_eq!(got, vec![chunk(35, 50), chunk(60, 70)]);

        // Pin the exact 16 KiB (`beg >> 14`) linear-index window boundaries across 3 windows.
        let windows = [vo(10), vo(40), vo(90)];
        assert_eq!(min_offset(&windows, 0), vo(10));
        assert_eq!(min_offset(&windows, 16_383), vo(10));
        assert_eq!(min_offset(&windows, 16_384), vo(40));
        assert_eq!(min_offset(&windows, 32_767), vo(40));
        assert_eq!(min_offset(&windows, 32_768), vo(90));
        assert_eq!(min_offset(&windows, 100_000), vo(90));
    }

    #[test]
    fn query_merges_overlapping_and_adjacent_chunks() {
        let bai = one_ref_query_index(
            vec![Bin {
                id: 0,
                chunks: vec![chunk(1, 5), chunk(5, 9), chunk(8, 12), chunk(20, 25)],
            }],
            Vec::new(),
        );
        assert_eq!(
            ok(bai.query_chunks(0, 0, 1)),
            vec![chunk(1, 12), chunk(20, 25)]
        );
    }

    #[test]
    fn query_with_no_matching_bin_is_empty_and_excludes_non_matching_bins() {
        let empty = one_ref_query_index(Vec::new(), Vec::new());
        assert!(ok(empty.query_chunks(0, 0, 100)).is_empty());

        // Pin `reg2bins`'s upper bound: bin 4681 covers [0, 16384), bin 4682 covers [16384, 32768).
        // Querying [0, 16384) must return ONLY bin 4681's chunk and exclude bin 4682.
        let bai = one_ref_query_index(
            vec![
                Bin {
                    id: 4681,
                    chunks: vec![chunk(10, 20)],
                },
                Bin {
                    id: 4682,
                    chunks: vec![chunk(30, 40)],
                },
            ],
            vec![vo(0), vo(0)],
        );
        assert_eq!(ok(bai.query_chunks(0, 0, 16_384)), vec![chunk(10, 20)]);
        assert!(ok(bai.query_chunks(0, 32_768, 49_152)).is_empty());
    }

    #[test]
    fn query_empty_region_is_empty() {
        let bai = sample_bai();
        assert!(ok(bai.query_chunks(0, 10, 10)).is_empty());
    }

    #[test]
    fn query_unknown_reference_is_refused() {
        let bai = sample_bai();
        assert_eq!(
            err(bai.query_chunks(5, 0, 10)),
            BaiError::RefOutOfRange {
                ref_id: 5,
                n_refs: 2
            }
        );
    }

    #[test]
    fn bad_magic_is_refused() {
        let bytes = cat(&[b"BAM\x01", &0_i32.to_le_bytes()]);
        assert_eq!(err(read_bai(&bytes)), BaiError::BadMagic);
    }

    #[test]
    fn truncated_header_is_refused() {
        let bytes = cat(&[b"BAI\x01", &[0u8, 0]]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::Truncated { field: "n_ref" }
        );
    }

    #[test]
    fn truncated_bin_is_refused() {
        let trunc_n_bin = cat(&[b"BAI\x01", &1_i32.to_le_bytes(), &[0u8, 0]]);
        assert_eq!(
            err(read_bai(&trunc_n_bin)),
            BaiError::Truncated { field: "n_bin" }
        );
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &[0u8, 0],
        ]);
        assert_eq!(err(read_bai(&bytes)), BaiError::Truncated { field: "bin" });
    }

    #[test]
    fn truncated_chunk_is_refused() {
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &0_u32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &5_u64.to_le_bytes(),
        ]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::Truncated { field: "chunk_end" }
        );
    }

    #[test]
    fn truncated_interval_is_refused() {
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &0_i32.to_le_bytes(),
            &2_i32.to_le_bytes(),
            &5_u64.to_le_bytes(),
        ]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::Truncated { field: "ioffset" }
        );
    }

    #[test]
    fn truncated_trailer_is_refused() {
        let mut bytes = ok(write_bai(&Bai {
            refs: Vec::new(),
            n_no_coor: None,
        }));
        bytes.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::Truncated { field: "n_no_coor" }
        );
    }

    #[test]
    fn trailing_bytes_are_refused() {
        let mut bytes = ok(write_bai(&Bai {
            refs: Vec::new(),
            n_no_coor: Some(1),
        }));
        bytes.push(0);
        assert_eq!(err(read_bai(&bytes)), BaiError::TrailingBytes { extra: 1 });
    }

    #[test]
    fn negative_count_is_refused() {
        let bytes = cat(&[b"BAI\x01", &(-1_i32).to_le_bytes()]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::NegativeCount {
                field: "n_ref",
                value: -1
            }
        );
    }

    #[test]
    fn chunk_with_begin_after_end_is_refused_on_read() {
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &0_u32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &9_u64.to_le_bytes(),
            &3_u64.to_le_bytes(),
            &0_i32.to_le_bytes(),
        ]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::ChunkOrder { ref_id: 0, bin: 0 }
        );
    }

    #[test]
    fn chunk_with_begin_after_end_is_refused_on_write() {
        let bai = one_ref_query_index(
            vec![Bin {
                id: 0,
                chunks: vec![chunk(9, 3)],
            }],
            Vec::new(),
        );
        assert_eq!(
            err(write_bai(&bai)),
            BaiError::ChunkOrder { ref_id: 0, bin: 0 }
        );
    }

    #[test]
    fn pseudo_bin_with_wrong_chunk_count_is_refused() {
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &PSEUDO_BIN.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &0_u64.to_le_bytes(),
        ]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::PseudoBin {
                ref_id: 0,
                reason: PseudoBinReason::ChunkCount(1),
            }
        );
    }

    #[test]
    fn pseudo_bin_among_regular_bins_is_refused_on_write() {
        let bai = one_ref_query_index(
            vec![Bin {
                id: PSEUDO_BIN,
                chunks: Vec::new(),
            }],
            Vec::new(),
        );
        let e = err(write_bai(&bai));
        assert_eq!(
            e,
            BaiError::PseudoBin {
                ref_id: 0,
                reason: PseudoBinReason::ReservedId,
            }
        );
        assert!(e.to_string().contains("reserved pseudo-bin id 37450"));
    }

    #[test]
    fn error_codes_and_display_cover_all_variants() {
        let cases: [(BaiError, &str, &str); 11] = [
            (BaiError::BadMagic, "BIO_ERR_BAI_MAGIC", "BAI\\1"),
            (
                BaiError::Truncated { field: "n_ref" },
                "BIO_ERR_BAI_TRUNCATED",
                "n_ref",
            ),
            (
                BaiError::NegativeCount {
                    field: "n_bin",
                    value: -3,
                },
                "BIO_ERR_BAI_NEGATIVE_COUNT",
                "-3",
            ),
            (
                BaiError::ChunkOrder { ref_id: 1, bin: 7 },
                "BIO_ERR_BAI_CHUNK_ORDER",
                "bin 7",
            ),
            (
                BaiError::PseudoBin {
                    ref_id: 0,
                    reason: PseudoBinReason::ChunkCount(1),
                },
                "BIO_ERR_BAI_PSEUDO_BIN",
                "requires 2 chunks, got 1",
            ),
            (
                BaiError::PseudoBin {
                    ref_id: 2,
                    reason: PseudoBinReason::Duplicate,
                },
                "BIO_ERR_BAI_PSEUDO_BIN",
                "duplicate pseudo-bin 37450",
            ),
            (
                BaiError::PseudoBin {
                    ref_id: 3,
                    reason: PseudoBinReason::ReservedId,
                },
                "BIO_ERR_BAI_PSEUDO_BIN",
                "reserved pseudo-bin id 37450",
            ),
            (
                BaiError::TrailingBytes { extra: 2 },
                "BIO_ERR_BAI_TRAILING_BYTES",
                "2 bytes",
            ),
            (
                BaiError::TooLarge { field: "n_intv" },
                "BIO_ERR_BAI_TOO_LARGE",
                "n_intv",
            ),
            (
                BaiError::RefOutOfRange {
                    ref_id: 4,
                    n_refs: 2,
                },
                "BIO_ERR_BAI_REF_RANGE",
                "reference 4",
            ),
            (
                BaiError::BegOutOfRange {
                    beg: MAX_REGION_END,
                    max: MAX_REGION_END,
                },
                "BIO_ERR_BAI_BEG_RANGE",
                "addressable limit 536870912",
            ),
        ];
        for (e, code, snippet) in cases {
            assert_eq!(e.code(), code);
            let msg = e.to_string();
            assert!(msg.starts_with(code), "msg={msg}");
            assert!(msg.contains(snippet), "msg={msg}");
            assert!(std::error::Error::source(&e).is_none());
            assert_eq!(e.clone(), e);
        }
        // Pin exact full Display strings (including reference id and cause) for all 3 PseudoBinReason variants.
        assert_eq!(
            BaiError::PseudoBin {
                ref_id: 0,
                reason: PseudoBinReason::ChunkCount(1),
            }
            .to_string(),
            "BIO_ERR_BAI_PSEUDO_BIN: reference 0 pseudo-bin 37450 requires 2 chunks, got 1"
        );
        assert_eq!(
            BaiError::PseudoBin {
                ref_id: 2,
                reason: PseudoBinReason::Duplicate,
            }
            .to_string(),
            "BIO_ERR_BAI_PSEUDO_BIN: reference 2 contains duplicate pseudo-bin 37450"
        );
        assert_eq!(
            BaiError::PseudoBin {
                ref_id: 3,
                reason: PseudoBinReason::ReservedId,
            }
            .to_string(),
            "BIO_ERR_BAI_PSEUDO_BIN: reference 3 regular bin uses reserved pseudo-bin id 37450"
        );
    }

    #[test]
    fn pseudo_bin_with_ref_beg_after_ref_end_is_refused_on_read_and_write() {
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &PSEUDO_BIN.to_le_bytes(),
            &2_i32.to_le_bytes(),
            &90_u64.to_le_bytes(), // ref_beg > ref_end
            &10_u64.to_le_bytes(), // ref_end
            &1_u64.to_le_bytes(),
            &0_u64.to_le_bytes(),
            &0_i32.to_le_bytes(),
        ]);
        assert_eq!(
            err(read_bai(&bytes)),
            BaiError::ChunkOrder {
                ref_id: 0,
                bin: PSEUDO_BIN
            }
        );

        let bai = Bai {
            refs: vec![RefIndex {
                bins: Vec::new(),
                intervals: Vec::new(),
                metadata: Some(RefMetadata {
                    ref_beg: vo(90),
                    ref_end: vo(10),
                    n_mapped: 1,
                    n_unmapped: 0,
                }),
            }],
            n_no_coor: None,
        };
        assert_eq!(
            err(write_bai(&bai)),
            BaiError::ChunkOrder {
                ref_id: 0,
                bin: PSEUDO_BIN
            }
        );
    }

    #[test]
    fn duplicate_regular_bin_is_refused() {
        // One reference listing bin 4681 twice, one chunk each, no linear index.
        let bin = cat(&[
            &4681_u32.to_le_bytes(),
            &1_i32.to_le_bytes(),
            &0x10_u64.to_le_bytes(),
            &0x20_u64.to_le_bytes(),
        ]);
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &2_i32.to_le_bytes(),
            &bin,
            &bin,
            &0_i32.to_le_bytes(),
        ]);
        let e = err(read_bai(&bytes));
        assert_eq!(
            e,
            BaiError::DuplicateBin {
                ref_id: 0,
                bin: 4681
            }
        );
        assert_eq!(e.code(), "BIO_ERR_BAI_DUPLICATE_BIN");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_BAI_DUPLICATE_BIN: reference 0 repeats bin 4681"
        );
    }

    #[test]
    fn duplicate_pseudo_bin_is_refused() {
        let pb = cat(&[
            &PSEUDO_BIN.to_le_bytes(),
            &2_i32.to_le_bytes(),
            &0_u64.to_le_bytes(),
            &10_u64.to_le_bytes(),
            &1_u64.to_le_bytes(),
            &0_u64.to_le_bytes(),
        ]);
        let bytes = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),
            &2_i32.to_le_bytes(),
            &pb,
            &pb,
            &0_i32.to_le_bytes(),
        ]);
        let e = err(read_bai(&bytes));
        assert_eq!(
            e,
            BaiError::PseudoBin {
                ref_id: 0,
                reason: PseudoBinReason::Duplicate,
            }
        );
        assert!(e.to_string().contains("duplicate pseudo-bin 37450"));
    }

    #[test]
    fn cursor_take_checked_add_overflow_is_refused() {
        let mut overflow = Cursor {
            bytes: &[],
            pos: usize::MAX,
        };
        assert_eq!(
            err(overflow.take(1, "overflow")),
            BaiError::Truncated { field: "overflow" }
        );
    }

    #[test]
    fn truncated_pseudo_bin_body_is_refused() {
        // Test truncation at every u64 field boundary (0, 8, 16, 24 bytes into the 32-byte body).
        let full_body = cat(&[
            &0x10_u64.to_le_bytes(), // ref_beg
            &0x20_u64.to_le_bytes(), // ref_end
            &5_u64.to_le_bytes(),    // n_mapped
            &1_u64.to_le_bytes(),    // n_unmapped
        ]);
        for cut in [0usize, 8, 16, 24, 31] {
            let bytes = cat(&[
                b"BAI\x01",
                &1_i32.to_le_bytes(),
                &1_i32.to_le_bytes(),
                &PSEUDO_BIN.to_le_bytes(),
                &2_i32.to_le_bytes(),
                &full_body[..cut],
            ]);
            assert_eq!(
                err(read_bai(&bytes)),
                BaiError::Truncated {
                    field: "pseudo_bin"
                },
                "cut={cut}"
            );
        }
    }

    #[test]
    fn reg2bins_past_max_region_end_is_empty_and_query_refuses() {
        assert!(reg2bins(MAX_REGION_END, MAX_REGION_END + 100).is_empty());
        assert!(reg2bins(u32::MAX - 10, u32::MAX).is_empty());
        let bai = sample_bai();
        assert!(matches!(
            err(bai.query_chunks(0, MAX_REGION_END, MAX_REGION_END + 100)),
            BaiError::BegOutOfRange { .. }
        ));

        // `min_offset` clamps a window past `intervals.len()` to the last recorded window's
        // floor (0x50): a coordinate-sorted record starting before window 1 (offset 0x10..0x60)
        // that spans past the last recorded window into window 99 survives pruning (end > 0x50),
        // while an earlier chunk ending at or below 0x50 is pruned.
        assert_eq!(min_offset(&[vo(0x10), vo(0x50)], 16_384 * 99), vo(0x50));
        let spanning = one_ref_query_index(
            vec![Bin {
                id: 0, // root bin covering the full 512 MiB reference
                chunks: vec![chunk(0x05, 0x50), chunk(0x10, 0x60)],
            }],
            vec![vo(0x10), vo(0x50)],
        );
        assert_eq!(
            ok(spanning.query_chunks(0, 16_384 * 99, 16_384 * 99 + 100)),
            vec![chunk(0x10, 0x60)]
        );
    }

    #[test]
    fn put_count_refuses_values_above_i32_max() {
        let mut out = Vec::new();
        assert_eq!(
            err(put_count(&mut out, (i32::MAX as usize) + 1, "n_bin")),
            BaiError::TooLarge { field: "n_bin" }
        );
    }

    #[test]
    fn write_bai_matches_hand_derived_samv1_layout() {
        // SAMv1 §5.2: magic("BAI\1"), n_ref=1, ref0: n_bin=2 (bin 4681 w/ 1 chunk + pseudo-bin 37450),
        // n_intv=1 (ioffset=0x10), optional trailer n_no_coor=7.
        let bai = Bai {
            refs: vec![RefIndex {
                bins: vec![Bin {
                    id: 4681,
                    chunks: vec![chunk(0x10, 0x90)],
                }],
                intervals: vec![vo(0x10)],
                metadata: Some(RefMetadata {
                    ref_beg: vo(0x10),
                    ref_end: vo(0x90),
                    n_mapped: 12,
                    n_unmapped: 3,
                }),
            }],
            n_no_coor: Some(7),
        };
        let expected = cat(&[
            b"BAI\x01",
            &1_i32.to_le_bytes(),      // n_ref
            &2_i32.to_le_bytes(),      // n_bin (1 regular + 1 pseudo)
            &4681_u32.to_le_bytes(),   // bin id
            &1_i32.to_le_bytes(),      // n_chunk
            &0x10_u64.to_le_bytes(),   // chunk_beg
            &0x90_u64.to_le_bytes(),   // chunk_end
            &37_450_u32.to_le_bytes(), // pseudo-bin id
            &2_i32.to_le_bytes(),      // n_chunk = 2
            &0x10_u64.to_le_bytes(),   // ref_beg
            &0x90_u64.to_le_bytes(),   // ref_end
            &12_u64.to_le_bytes(),     // n_mapped
            &3_u64.to_le_bytes(),      // n_unmapped
            &1_i32.to_le_bytes(),      // n_intv
            &0x10_u64.to_le_bytes(),   // ioffset[0]
            &7_u64.to_le_bytes(),      // n_no_coor
        ]);
        let bytes = ok(write_bai(&bai));
        assert_eq!(bytes, expected);
        assert_eq!(ok(read_bai(&bytes)), bai);
    }

    proptest::proptest! {
        #[test]
        fn read_bai_never_panics_on_arbitrary_bytes(raw in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..256)) {
            let _ = read_bai(&raw);
        }

        #[test]
        fn read_bai_never_panics_on_magic_prefixed_structured_bytes(
            n_ref in 0i32..4,
            n_bin in 0i32..4,
            tail in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..192),
        ) {
            let mut raw = Vec::with_capacity(12 + tail.len());
            raw.extend_from_slice(&MAGIC);
            raw.extend_from_slice(&n_ref.to_le_bytes());
            raw.extend_from_slice(&n_bin.to_le_bytes());
            raw.extend_from_slice(&tail);
            let _ = read_bai(&raw);
        }

        #[test]
        fn generated_bai_round_trips(
            bin_id in 0u32..=37_448,
            c_beg in 0u64..1_000_000,
            c_len in 0u64..100_000,
            ioff in 0u64..1_000_000,
            n_no_coor in proptest::option::of(0u64..10_000),
        ) {
            let bai = Bai {
                refs: vec![RefIndex {
                    bins: vec![Bin {
                        id: bin_id,
                        chunks: vec![chunk(c_beg, c_beg + c_len)],
                    }],
                    intervals: vec![vo(ioff)],
                    metadata: Some(RefMetadata {
                        ref_beg: vo(c_beg),
                        ref_end: vo(c_beg + c_len),
                        n_mapped: 1,
                        n_unmapped: 0,
                    }),
                }],
                n_no_coor,
            };
            let bytes = write_bai(&bai).expect("write");
            let back = read_bai(&bytes).expect("read");
            proptest::prop_assert_eq!(back, bai);
        }
    }
}
