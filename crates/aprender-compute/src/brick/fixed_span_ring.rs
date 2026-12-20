//! Pre-allocated, zero-allocation `[FixedSpan; 4096]` span ring buffer.

/// Fixed number of spans retained in a [`FixedSpanRing`] (power of two).
pub const FIXED_SPAN_RING_CAPACITY: usize = 4096;
const MASK: usize = FIXED_SPAN_RING_CAPACITY - 1;

/// Fixed-size, `Copy` trace span record (zero heap allocations on hot path).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[allow(missing_docs)]
pub struct FixedSpan {
    pub ts_ns: u64,
    pub dur_ns: u64,
    pub brick_id: u16,
    pub elements: u32,
}

/// Pre-allocated ring buffer of [`FIXED_SPAN_RING_CAPACITY`] [`FixedSpan`] entries.
#[derive(Debug)]
pub struct FixedSpanRing {
    entries: Box<[FixedSpan; FIXED_SPAN_RING_CAPACITY]>,
    write_pos: usize,
    len: usize,
    dropped: u64,
}

impl Default for FixedSpanRing {
    fn default() -> Self {
        Self::new()
    }
}

impl FixedSpanRing {
    /// Allocate the fixed `[FixedSpan; 4096]` backing buffer once up front.
    pub fn new() -> Self {
        let boxed = vec![FixedSpan::default(); FIXED_SPAN_RING_CAPACITY].into_boxed_slice();
        let entries = boxed.try_into().unwrap_or_else(|_| unreachable!());
        Self { entries, write_pos: 0, len: 0, dropped: 0 }
    }

    /// Push a span in O(1) with zero heap allocations, overwriting oldest if full.
    pub fn push(&mut self, span: FixedSpan) {
        self.entries[self.write_pos & MASK] = span;
        self.write_pos = self.write_pos.wrapping_add(1);
        let at_cap = u64::from(self.len == FIXED_SPAN_RING_CAPACITY);
        self.dropped = self.dropped.saturating_add(at_cap);
        self.len = (self.len + 1).min(FIXED_SPAN_RING_CAPACITY);
    }

    /// Number of retained spans currently in the ring.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the ring holds zero spans.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Cumulative count of oldest spans overwritten after reaching capacity.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Reset retained spans and drop counter without freeing backing capacity.
    pub(crate) fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
        self.dropped = 0;
    }

    /// Iterate retained spans in insertion order (oldest-to-newest pushed;
    /// `ts_ns` is relative to each span's launch epoch across `reset_epoch()`).
    pub fn iter(&self) -> impl Iterator<Item = &FixedSpan> {
        let start = self.write_pos.wrapping_sub(self.len) & MASK;
        (0..self.len).map(move |i| &self.entries[(start + i) & MASK])
    }
}
