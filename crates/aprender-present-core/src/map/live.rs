//! Client-side mirror of the live map columns (MAP-8, #7759).
//!
//! The client keeps one `f32` column per registered lens. A delta batch writes its changed cells
//! and then tells the layer-cache scheduler that the lens changed, so an active lens repaints its
//! lens layer once and an inactive lens renders nothing. A stale, repeated or gapped seq, an
//! out-of-range cell, a non-finite value or an unregistered lens refuses the whole batch and
//! changes nothing.
//!
//! [`hash_values`] is FNV-1a over the little-endian bits of each value. It is the same function as
//! aprender-serve `map_feed::hash_values`, so client and server agree on a column's hash.

use std::collections::BTreeMap;

use super::layers::{Layers, LensId, Outcome, Renders};
use super::MapError;

/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a hash of the little-endian bits of each value, in order.
///
/// Equal to aprender-serve `map_feed::hash_values` for the same values.
pub fn hash_values(values: &[f32]) -> u64 {
    // RED stub: the real fold lands in the GREEN commit.
    let _ = (values, FNV_OFFSET, FNV_PRIME);
    0
}

/// One lens column: the last applied seq and the cell values.
#[derive(Debug, Clone, PartialEq)]
struct Column {
    seq: u64,
    values: Vec<f32>,
}

/// Client mirror of every registered lens column.
///
/// A lens must be [`register`](Self::register)ed with its cell count before any batch for it is
/// accepted. Seq numbers start at 0 and each batch must carry exactly the next one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveColumns {
    columns: BTreeMap<LensId, Column>,
}

impl LiveColumns {
    /// Registers `lens` with `cells` cells, all `0.0`, at seq 0.
    ///
    /// Refuses a lens that is already registered, so a re-register cannot reset a column.
    pub fn register(&mut self, lens: LensId, cells: usize) -> Result<(), MapError> {
        if self.columns.contains_key(&lens) {
            return Err(MapError::DuplicateLens(lens));
        }
        self.columns.insert(
            lens,
            Column {
                seq: 0,
                values: vec![0.0; cells],
            },
        );
        Ok(())
    }

    /// Last applied seq of `lens`, or `None` if it is not registered.
    pub fn seq(&self, lens: LensId) -> Option<u64> {
        self.columns.get(&lens).map(|c| c.seq)
    }

    /// Cell values of `lens`, or `None` if it is not registered.
    pub fn values(&self, lens: LensId) -> Option<&[f32]> {
        self.columns.get(&lens).map(|c| c.values.as_slice())
    }

    /// FNV-1a hash of the cell values of `lens`, or `None` if it is not registered.
    pub fn hash(&self, lens: LensId) -> Option<u64> {
        self.values(lens).map(hash_values)
    }

    /// Applies one delta batch to `lens` and reports the renders it caused.
    ///
    /// `seq` must be exactly one more than the lens's last seq. Every cell must be below the
    /// column length and every value finite; a repeated lens batch with the same cell keeps the
    /// later value. On success the cells are written and `cache` is told the lens changed. A
    /// refusal changes neither the mirror nor the cache.
    pub fn apply_batch(
        &mut self,
        cache: &mut Layers,
        lens: LensId,
        seq: u64,
        changes: &[(u32, f32)],
    ) -> Result<Outcome, MapError> {
        // RED stub: refuses nothing and writes nothing. The GREEN commit adds the checks.
        let _ = (cache, lens, seq, changes);
        Ok(Outcome {
            renders: Renders::default(),
            frame_requested: false,
        })
    }
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
