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
    pub level: u8,
    pub event_kind: u8,
    pub trace_id: u32,
    pub span_id: u32,
    pub parent_span_id: u32,
    pub elements: u32,
    pub msg_id: u32,
}

/// Pre-allocated ring buffer of [`FIXED_SPAN_RING_CAPACITY`] [`FixedSpan`] entries.
#[derive(Debug)]
pub struct FixedSpanRing {
    entries: Box<[FixedSpan; FIXED_SPAN_RING_CAPACITY]>,
    write_pos: usize,
    len: usize,
    dropped: u64,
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
        self.dropped = self.dropped.saturating_add(u64::from(self.len == FIXED_SPAN_RING_CAPACITY));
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

    /// Count of oldest spans overwritten after reaching capacity.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Iterate retained spans in chronological (oldest-to-newest) order.
    pub fn iter(&self) -> impl Iterator<Item = &FixedSpan> {
        let start = self.write_pos.wrapping_sub(self.len) & MASK;
        (0..self.len).map(move |i| &self.entries[(start + i) & MASK])
    }

    /// Cold-path drain: NDJSON export; clears retained entries, preserves capacity & `dropped()`.
    pub fn drain_spans_ndjson(&mut self) -> String {
        let mut out = String::with_capacity(self.len.saturating_mul(160));
        for line in self.iter().filter_map(|s| serde_json::to_string(s).ok()) {
            out.push_str(&line);
            out.push('\n');
        }
        self.len = 0;
        out
    }

    /// Cold-path export: format retained spans as Chrome Trace Event JSON (`traceEvents`).
    pub fn export_chrome_trace(&self) -> String {
        let evs: Vec<String> = self.iter().map(|s| {
            let args = serde_json::to_string(s).unwrap_or_else(|_| "{}".into());
            format!(r#"{{"name":"brick_{}","ph":"X","ts":{:.3},"dur":{:.3},"pid":1,"tid":{},"args":{args}}}"#, s.brick_id, s.ts_ns as f64 / 1e3, s.dur_ns as f64 / 1e3, s.trace_id)
        }).collect();
        format!(r#"{{"traceEvents":[{}]}}"#, evs.join(","))
    }
}
