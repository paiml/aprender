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

use super::column_histogram::{rebuild, Bins, ColumnHistogram};
use super::layers::{Event, Layers, LensId, Outcome};
use super::MapError;

/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a hash of the little-endian bits of each value, in order.
///
/// Equal to aprender-serve `map_feed::hash_values` for the same values.
pub fn hash_values(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(FNV_OFFSET, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
        })
}

/// True when `cell` indexes a column of `cells` cells.
fn in_range(cell: u32, cells: usize) -> bool {
    usize::try_from(cell).is_ok_and(|i| i < cells)
}

/// One lens column: the last applied seq and the cell values.
#[derive(Debug, Clone, PartialEq)]
struct Column {
    seq: u64,
    values: Vec<f32>,
    hist: Option<ColumnHistogram>,
}

impl Column {
    /// Writes one in-range cell and moves it between histogram bins. Out-of-range cells are
    /// ignored here; `apply_batch` has already refused them.
    fn write(&mut self, cell: u32, value: f32) {
        let Some(i) = usize::try_from(cell)
            .ok()
            .filter(|&i| i < self.values.len())
        else {
            return;
        };
        let old = self.values[i];
        self.values[i] = value;
        if let Some(hist) = self.hist.as_mut() {
            let in_sync = hist.replace(Some(old), Some(value));
            debug_assert!(in_sync, "histogram drifted from lens column");
        }
    }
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
                hist: None,
            },
        );
        Ok(())
    }

    /// Attaches a histogram with `bins` edges to `lens`, counted from its current values.
    ///
    /// Refuses an unregistered lens and a lens that already has a histogram. After this the
    /// histogram follows every applied batch and snapshot.
    pub fn attach_histogram(&mut self, lens: LensId, bins: Bins) -> Result<(), MapError> {
        let col = self
            .columns
            .get_mut(&lens)
            .ok_or(MapError::UnknownLens(lens))?;
        if col.hist.is_some() {
            return Err(MapError::DuplicateLens(lens));
        }
        let cells: Vec<Option<f32>> = col.values.iter().map(|&v| Some(v)).collect();
        col.hist = Some(rebuild(bins, &cells));
        Ok(())
    }

    /// Histogram of `lens`, or `None` if the lens is unregistered or has none attached.
    pub fn histogram(&self, lens: LensId) -> Option<&ColumnHistogram> {
        self.columns.get(&lens).and_then(|c| c.hist.as_ref())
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
    /// A stale or repeated `seq` is refused with [`MapError::BadSeq`]. The client treats it as an
    /// error. aprender-serve's `Mirror::apply_batch` skips the same batch and returns `Ok`. This
    /// difference is deliberate.
    ///
    /// `seq` must be exactly one more than the lens's last seq. Every cell must be below the
    /// column length and every value non-infinite (`f32::NAN` is accepted as explicit `NO_DATA`,
    /// while `±Inf` is refused with [`MapError::NonFinite`]). A cell named twice in one batch
    /// keeps its later value. All checks run before any write. On success the cells are written
    /// and `cache` is told the lens changed. A refusal changes neither the mirror nor the cache.
    pub fn apply_batch(
        &mut self,
        cache: &mut Layers,
        lens: LensId,
        seq: u64,
        changes: &[(u32, f32)],
    ) -> Result<Outcome, MapError> {
        let col = self
            .columns
            .get_mut(&lens)
            .ok_or(MapError::UnknownLens(lens))?;
        if col.seq.checked_add(1) != Some(seq) {
            return Err(MapError::BadSeq {
                have: col.seq,
                got: seq,
            });
        }
        let cells = col.values.len();
        if changes.iter().any(|&(c, _)| !in_range(c, cells)) {
            return Err(MapError::OutOfRange("cell"));
        }
        if changes.iter().any(|&(_, v)| v.is_infinite()) {
            return Err(MapError::NonFinite("value"));
        }
        for &(cell, value) in changes {
            col.write(cell, value);
        }
        col.seq = seq;
        cache.handle(Event::LensDelta(lens))
    }

    /// Makes `lens` the active lens of `cache`, after checking it is registered here.
    ///
    /// An unregistered `lens` is refused with [`MapError::UnknownLens`] before the cache is
    /// touched, so the active lens, the render counts and the cache state are unchanged. A
    /// registered lens is switched exactly as [`Layers::handle`] with [`Event::LensSwitch`] does.
    pub fn switch_lens(&self, cache: &mut Layers, lens: LensId) -> Result<Outcome, MapError> {
        if !self.columns.contains_key(&lens) {
            return Err(MapError::UnknownLens(lens));
        }
        cache.handle(Event::LensSwitch(lens))
    }

    /// Replaces the whole column of `lens` with a snapshot taken at `seq`, then reports the renders.
    ///
    /// This is the resync path after a gap or a late join: the next batch must carry `seq + 1`.
    /// `values` must have the registered cell count, no value may be infinite (`f32::NAN` is
    /// accepted as explicit `NO_DATA`), and `hash` must equal [`hash_values`]`(&values)`. Each
    /// check runs before any write, so a refusal changes neither the mirror nor the cache. On
    /// success the cache is told the lens changed, so the renders follow the active/inactive rule
    /// of [`apply_batch`](Self::apply_batch).
    pub fn apply_snapshot(
        &mut self,
        cache: &mut Layers,
        lens: LensId,
        seq: u64,
        values: Vec<f32>,
        hash: u64,
    ) -> Result<Outcome, MapError> {
        let col = self
            .columns
            .get_mut(&lens)
            .ok_or(MapError::UnknownLens(lens))?;
        if values.len() != col.values.len() {
            return Err(MapError::LengthMismatch);
        }
        if values.iter().any(|v| v.is_infinite()) {
            return Err(MapError::NonFinite("value"));
        }
        if hash_values(&values) != hash {
            return Err(MapError::Malformed("snapshot hash"));
        }
        let old = std::mem::replace(&mut col.values, values);
        if let Some(hist) = col.hist.as_mut() {
            for (&before, &after) in old.iter().zip(&col.values) {
                if before.to_bits() != after.to_bits() {
                    let in_sync = hist.replace(Some(before), Some(after));
                    debug_assert!(in_sync, "histogram drifted from lens column");
                }
            }
        }
        col.seq = seq;
        cache.handle(Event::LensDelta(lens))
    }
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
