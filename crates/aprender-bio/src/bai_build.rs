//! Builds a BAI index from a coordinate-sorted BAM (SAMv1 §5.2, §5.3) (`BIO-BAI-002`).
//!
//! A record's stored `bin` field is ignored: the bin comes from [`reg2bin`]. A read
//! covers the reference bases its CIGAR consumes, or one base when that is none or the
//! read is flagged unmapped. Unmapped reads placed on a reference are indexed like any
//! other. A linear-index window no read overlaps takes the next window's value.
//! The output is a valid index, not a byte-for-byte copy of another tool's.

use std::fmt;

use crate::bai::{
    Bai, Bin, Chunk, RefIndex, RefMetadata, VirtualOffset, BIN_LEVELS, MAX_REGION_END,
};
use crate::bam::{parse_payload_with_bounds, BamError, BamRecord, BamRef};
use crate::bgzf::{self, BlockSpan};
use crate::sam::CigarKind::{Deletion, Match, SeqMatch, SeqMismatch, Skip};

/// A refusal while building a BAI index. The string is the name of the refused read.
#[derive(Debug)]
pub enum BaiBuildError {
    /// The input is not a readable BAM.
    Bam(BamError),
    /// The read comes before its predecessor in coordinate order.
    Unsorted(String),
    /// The read names a reference but has no position.
    NoPosition(String),
    /// The read reaches past base `2^29`, the last one a BAI bin covers.
    BeyondLimit(String),
}

impl fmt::Display for BaiBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bam(e) => write!(f, "BIO_ERR_BAI_BAM: {e}"),
            Self::Unsorted(read) => write!(
                f,
                "BIO_ERR_BAI_UNSORTED: read {read} is out of order; sort the BAM by coordinate first"
            ),
            Self::NoPosition(read) => write!(
                f,
                "BIO_ERR_BAI_NO_POSITION: read {read} has a reference but no position"
            ),
            Self::BeyondLimit(read) => write!(
                f,
                "BIO_ERR_BAI_BEYOND_LIMIT: read {read} reaches past 512 Mb (2^29 bases), the BAI limit; this BAM needs a CSI index"
            ),
        }
    }
}

impl std::error::Error for BaiBuildError {}

impl From<BamError> for BaiBuildError {
    fn from(e: BamError) -> Self {
        Self::Bam(e)
    }
}

/// The smallest bin that holds all of `[beg, end)` (SAMv1 §5.3, `reg2bin`), or `None`
/// when the range is empty or reaches past `2^29`.
#[must_use]
pub fn reg2bin(beg: u32, end: u32) -> Option<u32> {
    if beg >= end || end > MAX_REGION_END {
        return None;
    }
    let mut finest_first = BIN_LEVELS.iter().rev();
    let level = finest_first.find(|&&(shift, _)| beg >> shift == (end - 1) >> shift);
    Some(level.map_or(0, |&(shift, base)| base + (beg >> shift)))
}

/// Builds the BAI index of a BGZF-framed, coordinate-sorted BAM.
///
/// # Errors
///
/// Returns a [`BaiBuildError`] for bytes that are not a readable BAM, and for a read
/// that is out of order, has a reference but no position, or ends past `2^29`.
pub fn build_bai(bytes: &[u8]) -> Result<Bai, BaiBuildError> {
    let (references, reads, n_no_coor) = place_reads(bytes)?;
    let mut refs = vec![RefIndex::default(); references.len()];
    for read in reads {
        let end = u32::try_from(read.end).unwrap_or(u32::MAX);
        let bin = reg2bin(read.beg, end).ok_or(BaiBuildError::BeyondLimit(read.name))?;
        add_read(&mut refs[read.ref_id], bin, read.chunk, end, read.mapped);
    }
    Ok(Bai {
        refs,
        n_no_coor: Some(n_no_coor),
    })
}

/// A read with a coordinate: the range it covers and where it lies in the file.
pub(crate) struct PlacedRead {
    pub(crate) name: String,
    /// Always the index of a reference in the header.
    pub(crate) ref_id: usize,
    pub(crate) beg: u32,
    pub(crate) end: u64,
    pub(crate) chunk: Chunk,
    pub(crate) mapped: bool,
}

/// The references and reads of a coordinate-sorted BAM, and how many reads have no place.
type Placed = (Vec<BamRef>, Vec<PlacedRead>, u64);

/// Places every read of a BGZF-framed, coordinate-sorted BAM.
pub(crate) fn place_reads(bytes: &[u8]) -> Result<Placed, BaiBuildError> {
    let (payload, blocks) = bgzf::decompress_with_blocks(bytes).map_err(BamError::from)?;
    let (bam, bounds) = parse_payload_with_bounds(&payload)?;
    let offsets = Offsets::new(&blocks);
    let mut reads = Vec::new();
    let mut n_no_coor = 0;
    let mut previous = (0, -1);
    for (read, span) in bam.records.iter().zip(bounds.windows(2)) {
        let name = || read.read_name.clone();
        // Reads without a reference (id -1) sort last, whatever their position.
        let key = usize::try_from(read.ref_id).map_or((usize::MAX, -1), |id| (id, read.pos));
        if key < previous {
            return Err(BaiBuildError::Unsorted(name()));
        }
        previous = key;
        if key.0 >= bam.header.references.len() {
            n_no_coor += 1;
            continue;
        }
        let beg = u32::try_from(read.pos).map_err(|_| BaiBuildError::NoPosition(name()))?;
        reads.push(PlacedRead {
            name: name(),
            ref_id: key.0,
            beg,
            end: reference_end(beg, read),
            chunk: Chunk {
                begin: offsets.at(span[0]),
                end: offsets.at(span[1]),
            },
            mapped: !is_unmapped(read),
        });
    }
    Ok((bam.header.references, reads, n_no_coor))
}

fn is_unmapped(read: &BamRecord) -> bool {
    read.flag & 0x4 != 0
}

/// The end of the reference range `read` covers from `beg`, exclusive.
fn reference_end(beg: u32, read: &BamRecord) -> u64 {
    let ops = read.cigar.iter().filter(|op| {
        let consumes = matches!(op.kind, Match | Deletion | Skip | SeqMatch | SeqMismatch);
        consumes && !is_unmapped(read)
    });
    let span: u64 = ops.map(|op| u64::from(op.len)).sum();
    u64::from(beg) + span.max(1)
}

/// Adds a read ending at `end` to its reference's index. Reads come in sorted order.
pub(crate) fn add_read(index: &mut RefIndex, id: u32, chunk: Chunk, end: u32, mapped: bool) {
    add_chunk(index, id, chunk, mapped);
    // A window an earlier read reached already holds that read's lower offset.
    let windows = ((end - 1) >> 14) as usize + 1;
    if index.intervals.len() < windows {
        index.intervals.resize(windows, chunk.begin);
    }
}

/// Adds a read to its bin and to its reference's statistics, not to the linear index.
pub(crate) fn add_chunk(index: &mut RefIndex, id: u32, chunk: Chunk, mapped: bool) {
    let at = index.bins.binary_search_by_key(&id, |bin| bin.id);
    let at = at.unwrap_or_else(|at| {
        let chunks = Vec::new();
        index.bins.insert(at, Bin { id, chunks });
        at
    });
    let chunks = &mut index.bins[at].chunks;
    match chunks.last_mut() {
        Some(last) if last.end == chunk.begin => last.end = chunk.end,
        _ => chunks.push(chunk),
    }
    let stats = index.metadata.get_or_insert(RefMetadata {
        ref_beg: chunk.begin,
        ref_end: chunk.end,
        n_mapped: 0,
        n_unmapped: 0,
    });
    stats.ref_end = chunk.end;
    stats.n_mapped += u64::from(mapped);
    stats.n_unmapped += u64::from(!mapped);
}

/// Payload start, payload end and file offset of each BGZF block.
pub(crate) struct Offsets(Vec<(usize, usize, usize)>);

impl Offsets {
    pub(crate) fn new(spans: &[BlockSpan]) -> Self {
        let mut end = 0;
        let place = |span: &BlockSpan| {
            let start = end;
            end += span.uncompressed_len;
            (start, end, span.coffset)
        };
        Self(spans.iter().map(place).collect())
    }

    /// The virtual offset of payload byte `pos`. The end of the payload maps to the
    /// last block, which is the empty EOF block.
    pub(crate) fn at(&self, pos: usize) -> VirtualOffset {
        let found = self.0.partition_point(|&(_, end, _)| end <= pos);
        let block = self.0.get(found).or(self.0.last());
        let (start, _, coffset) = block.copied().unwrap_or_default();
        VirtualOffset(((coffset as u64) << 16) | (pos - start) as u64)
    }
}

#[cfg(test)]
#[path = "bai_build_tests.rs"]
pub(crate) mod tests;
