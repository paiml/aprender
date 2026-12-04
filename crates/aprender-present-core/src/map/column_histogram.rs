//! Per-lens histogram of cell values with fixed bin edges (MAP-8, #7551 item 4).
//!
//! The bins are `count` equal-width bins over `[min, max]`, fixed when the histogram is built.
//! A value below `min` lands in bin 0 and a value at or above `max` lands in the last bin, so
//! every finite value has a bin. An infinite value clamps the same way. NaN and a missing cell
//! (`None`) are both counted in one separate `no_data` counter and no bin. A histogram therefore
//! always satisfies `total() == cells`.
//!
//! [`ColumnHistogram::replace`] moves one cell from its old slot to its new slot in O(1). That is what
//! [`LiveColumns`](super::live::LiveColumns) calls for each changed cell. [`rebuild`] recounts
//! every cell from scratch and is the oracle the incremental path is checked against.

use super::MapError;

/// Equal-width bin edges over `[min, max]`, with `count` bins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bins {
    min: f64,
    max: f64,
    count: usize,
}

impl Bins {
    /// Builds `count` equal-width bins over `[min, max]`.
    ///
    /// Refuses a non-finite bound, a `min` that is not strictly below `max`, and a zero `count`.
    pub fn new(min: f64, max: f64, count: usize) -> Result<Self, MapError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(MapError::NonFinite("bin edge"));
        }
        if min >= max {
            return Err(MapError::InvertedBounds);
        }
        if count == 0 {
            return Err(MapError::OutOfRange("bin count"));
        }
        Ok(Self { min, max, count })
    }

    /// Number of bins.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Bin index of a finite-or-infinite, non-NaN value, clamped to `0..count`.
    fn index(&self, x: f64) -> usize {
        // Halve both terms before subtracting. `max - min` overflows to +inf for wide edges such
        // as (-1e308, 1e308), which made +inf a NaN fraction and every finite value bin 0. Halving
        // is exact in binary floating point, so the fraction is unchanged when no overflow occurs.
        let span = self.max / 2.0 - self.min / 2.0;
        let fraction = (x / 2.0 - self.min / 2.0) / span;
        if fraction.is_nan() {
            return 0;
        }
        let scaled = fraction * self.count as f64;
        let last = self.count - 1;
        let floor = scaled.floor();
        if floor <= 0.0 {
            0
        } else if floor >= last as f64 {
            last
        } else {
            // `floor` is finite and strictly between 0 and `last`, so the cast is exact.
            floor as usize
        }
    }
}

/// Where one cell is counted: a bin, or the no-data counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    NoData,
    Bin(usize),
}

/// Bin counts of one lens. See the module docs for the clamp and no-data rules.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnHistogram {
    bins: Bins,
    counts: Vec<u64>,
    no_data: u64,
}

impl ColumnHistogram {
    /// An empty histogram with the given edges.
    pub fn empty(bins: Bins) -> Self {
        Self {
            bins,
            counts: vec![0; bins.count],
            no_data: 0,
        }
    }

    /// The bin edges this histogram was built with.
    pub fn bins(&self) -> Bins {
        self.bins
    }

    /// Count per bin, in bin order.
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Number of cells with no value (`None` or NaN).
    pub fn no_data(&self) -> u64 {
        self.no_data
    }

    /// Number of cells counted, bins and no-data together.
    pub fn total(&self) -> u64 {
        self.counts.iter().sum::<u64>() + self.no_data
    }

    fn slot(&self, value: Option<f32>) -> Slot {
        match value {
            Some(v) if !v.is_nan() => Slot::Bin(self.bins.index(f64::from(v))),
            _ => Slot::NoData,
        }
    }

    fn add(&mut self, slot: Slot) {
        match slot {
            Slot::NoData => self.no_data += 1,
            Slot::Bin(i) => self.counts[i] += 1,
        }
    }

    /// Removes one cell from `slot`. Returns `false` and changes nothing if the slot is empty.
    fn remove(&mut self, slot: Slot) -> bool {
        let count = match slot {
            Slot::NoData => &mut self.no_data,
            Slot::Bin(i) => &mut self.counts[i],
        };
        match count.checked_sub(1) {
            Some(n) => {
                *count = n;
                true
            }
            None => false,
        }
    }

    /// Counts one new cell with value `value` (`None` for no data).
    pub fn insert(&mut self, value: Option<f32>) {
        let slot = self.slot(value);
        self.add(slot);
    }

    /// Moves one cell from the slot of `old` to the slot of `new`.
    ///
    /// Decrements the old slot and increments the new one; the same slot leaves the histogram
    /// unchanged. If the old slot is already empty the histogram has drifted from its cells:
    /// nothing is changed (the total still equals the cell count) and `false` is returned.
    #[must_use = "false means the histogram drifted from its cells"]
    pub fn replace(&mut self, old: Option<f32>, new: Option<f32>) -> bool {
        let from = self.slot(old);
        let to = self.slot(new);
        if !self.remove(from) {
            return false;
        }
        self.add(to);
        true
    }
}

/// Oracle: counts every cell from scratch with the given edges.
///
/// Brute force by design. It shares only the slot rule with the incremental path, not the
/// delta bookkeeping, so an incremental histogram that drifts from it is a bug.
pub fn rebuild(bins: Bins, cells: &[Option<f32>]) -> ColumnHistogram {
    let mut hist = ColumnHistogram::empty(bins);
    for &cell in cells {
        hist.insert(cell);
    }
    hist
}

#[cfg(test)]
#[path = "column_histogram_tests.rs"]
mod tests;
