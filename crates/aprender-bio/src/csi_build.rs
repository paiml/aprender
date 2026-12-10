//! Builds a CSI index from a coordinate-sorted BAM (CSIv1 §2) (`BIO-CSI-002`).
//!
//! Reads are placed as in [`crate::bai_build`]. The depth is the smallest whose bins
//! cover the longest reference, so references past `2^29` bases, which BAI cannot
//! hold, are indexed. The output is a valid index, not a byte-for-byte copy of
//! another tool's.

use std::fmt;

use crate::bai::{RefIndex, VirtualOffset};
use crate::bai_build::{add_chunk, place_reads, BaiBuildError};
use crate::csi::{bin_id, level_base, validate_geometry, Csi, CsiBin, CsiError, CsiRefIndex};

/// A refusal while building a CSI index.
#[derive(Debug)]
pub enum CsiBuildError {
    /// The input is not a BAM whose reads can be placed; the inner error says why.
    Reads(BaiBuildError),
    /// No valid index has this `min_shift` and is deep enough for the references.
    Geometry(CsiError),
    /// The named read reaches past the last base the index covers.
    BeyondSpan(String),
}

impl fmt::Display for CsiBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reads(e) => write!(f, "BIO_ERR_CSI_READS: {e}"),
            Self::Geometry(e) => e.fmt(f),
            Self::BeyondSpan(read) => write!(
                f,
                "BIO_ERR_CSI_BEYOND_SPAN: read {read} reaches past the bins, which cover the header's longest reference"
            ),
        }
    }
}

impl std::error::Error for CsiBuildError {}

/// The smallest bin that holds all of `[beg, end)` (CSIv1 §2, `reg2bin`), or `None`
/// when the range is empty, reaches past `2^(min_shift + 3 * depth)`, or the geometry
/// is invalid.
#[must_use]
pub fn reg2bin(beg: u64, end: u64, min_shift: u8, depth: u8) -> Option<u32> {
    validate_geometry(min_shift, depth).ok()?;
    let top = u32::from(min_shift) + 3 * u32::from(depth);
    if beg >= end || end > 1 << top {
        return None;
    }
    (0..=u32::from(depth)).rev().find_map(|level| {
        let shift = top - 3 * level;
        let fits = beg >> shift == (end - 1) >> shift;
        fits.then(|| bin_id(level_base(level) + (beg >> shift)))
    })
}

/// The smallest depth whose bins cover a reference of `longest` bases.
///
/// # Errors
///
/// Returns [`CsiError::MinShift`] or [`CsiError::Span`] for a bad `min_shift`, and
/// [`CsiError::Depth`] when even depth 10 is too shallow.
pub fn depth_for(longest: u64, min_shift: u8) -> Result<u8, CsiError> {
    validate_geometry(min_shift, 1)?;
    let covers = |&depth: &u8| {
        let span = 1_u64.checked_shl(u32::from(min_shift + 3 * depth));
        span.is_none_or(|span| longest <= span)
    };
    let depth = (1..=10).find(covers).ok_or(CsiError::Depth { value: 11 })?;
    validate_geometry(min_shift, depth)?;
    Ok(depth)
}

/// Builds the CSI index of a BGZF-framed, coordinate-sorted BAM. The smallest bins
/// span `2^min_shift` bases; 14 gives the bins of a BAI index.
///
/// # Errors
///
/// Returns a [`CsiBuildError`] for bytes that are not a readable BAM, for a read that
/// is out of order, has a reference but no position, or ends past the bins, and for a
/// `min_shift` that no valid index can have.
pub fn build_csi(bytes: &[u8], min_shift: u8) -> Result<Csi, CsiBuildError> {
    let (references, reads, n_no_coor) = place_reads(bytes).map_err(CsiBuildError::Reads)?;
    let longest = references.iter().map(|r| u64::from(r.length)).max();
    let depth = depth_for(longest.unwrap_or(0), min_shift).map_err(CsiBuildError::Geometry)?;
    // `reach` holds, in file order, the end and offset of each read that ends past all
    // reads before it.
    let mut refs = vec![(RefIndex::default(), Vec::new()); references.len()];
    for read in reads {
        let bin = reg2bin(u64::from(read.beg), read.end, min_shift, depth)
            .ok_or(CsiBuildError::BeyondSpan(read.name))?;
        let (index, reach) = &mut refs[read.ref_id];
        if reach.last().is_none_or(|&(end, _)| end < read.end) {
            reach.push((read.end, read.chunk.begin));
        }
        add_chunk(index, bin, read.chunk, read.mapped);
    }
    let refs = refs.into_iter().map(|(index, reach)| {
        let bins = index.bins.into_iter().map(|bin| CsiBin {
            id: bin.id,
            loffset: loffset(bin.id, &reach, min_shift, depth),
            chunks: bin.chunks,
        });
        CsiRefIndex {
            bins: bins.collect(),
            metadata: index.metadata,
        }
    });
    Ok(Csi {
        min_shift,
        depth,
        aux: Vec::new(),
        refs: refs.collect(),
        n_no_coor: Some(n_no_coor),
    })
}

/// The offset of the first read to overlap bin `id`.
fn loffset(id: u32, reach: &[(u64, VirtualOffset)], min_shift: u8, depth: u8) -> VirtualOffset {
    let (id, depth) = (u64::from(id), u32::from(depth));
    let mut levels = (0..=depth).rev();
    let level = levels.find(|&l| level_base(l) <= id).unwrap_or(0);
    let start = (id - level_base(level)) << (u32::from(min_shift) + 3 * (depth - level));
    // The first read to end past the bin's start overlaps the bin: it starts no later
    // than the bin's own reads do.
    let first = reach.partition_point(|&(end, _)| end <= start);
    reach.get(first).map_or(VirtualOffset(0), |&(_, at)| at)
}

#[cfg(test)]
#[path = "csi_build_tests.rs"]
mod tests;
