//! Columnar delta wire codec (APR-MAP-001 MAP-8, #7551 item 1).
//!
//! One delta batch for one lens as a flat byte string. Every integer and float is little-endian.
//!
//! | offset | size | field                                              |
//! |--------|------|----------------------------------------------------|
//! | 0      | 1    | magic `0xD1`                                       |
//! | 1      | 1    | version `1`                                        |
//! | 2      | 4    | lens, `u32`                                        |
//! | 6      | 8    | seq, `u64`                                         |
//! | 14     | 4    | cell count `n`, `u32`                              |
//! | 18     | 4    | value count `m`, `u32`                             |
//! | 22     | 4n   | cells, each `u32`                                  |
//! | 22+4n  | 4m   | values, each the `f32` bit pattern as `u32`        |
//!
//! The total length is `22 + 4n + 4m`. [`Delta::decode`] refuses, and never panics, on: input
//! shorter than the header or the declared body (truncated); input longer than the declared body
//! (trailing bytes); a wrong magic or version; a cell count that differs from the value count
//! ([`MapError::LengthMismatch`]); and counts whose byte size overflows `usize`. Values are not
//! checked for finiteness here; [`super::LiveColumns::apply_batch`] refuses non-finite values.

use super::{LensId, MapError};

/// First byte of every encoded delta.
const MAGIC: u8 = 0xD1;
/// Format version this codec reads and writes.
const VERSION: u8 = 1;
/// Bytes before the cells: magic, version, lens, seq, cell count, value count.
const HEADER_LEN: usize = 22;
/// Refusal for any input that ends before the bytes its header declares.
const TRUNCATED: MapError = MapError::Malformed("delta truncated");

/// One delta batch for one lens, as the live mirror consumes it.
///
/// `cells[i]` is written with `values[i]`. Decoding refuses a delta whose two vectors differ in
/// length, so a decoded `Delta` always has `cells.len() == values.len()`.
#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    /// The lens the batch applies to.
    pub lens: LensId,
    /// The batch sequence number, one past the lens's last applied seq.
    pub seq: u64,
    /// Cell indices written by this batch.
    pub cells: Vec<u32>,
    /// New value for each cell, in the same order as `cells`.
    pub values: Vec<f32>,
}

/// Count field for a length. A length above `u32::MAX` saturates, so the encoding carries more
/// bytes than its count declares and [`Delta::decode`] refuses it as trailing bytes.
fn count_field(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Cursor over the input that hands out fixed-size arrays and never indexes.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    /// Takes the next `N` bytes, or refuses with the truncated error if fewer remain.
    fn take<const N: usize>(&mut self) -> Result<[u8; N], MapError> {
        let (head, tail) = self.0.split_at_checked(N).ok_or(TRUNCATED)?;
        self.0 = tail;
        head.try_into().map_err(|_| TRUNCATED)
    }
}

impl Delta {
    /// Returns `true` when `bytes` begins with the `0xD1` delta frame magic byte.
    #[must_use]
    pub fn is_delta_frame(bytes: &[u8]) -> bool {
        bytes.first() == Some(&MAGIC)
    }

    /// Encodes the delta in the layout documented at the top of this module.
    pub fn encode(&self) -> Vec<u8> {
        let body = self
            .cells
            .len()
            .saturating_add(self.values.len())
            .saturating_mul(4);
        let mut out = Vec::with_capacity(HEADER_LEN.saturating_add(body));
        out.push(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&self.lens.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&count_field(self.cells.len()).to_le_bytes());
        out.extend_from_slice(&count_field(self.values.len()).to_le_bytes());
        for cell in &self.cells {
            out.extend_from_slice(&cell.to_le_bytes());
        }
        for value in &self.values {
            out.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        out
    }

    /// Decodes one delta, refusing any input that is not exactly one well-formed encoding.
    ///
    /// Never panics. Every refusal is a [`MapError`]: `Malformed("delta truncated")`,
    /// `Malformed("delta trailing bytes")`, `Malformed("delta magic")`,
    /// `Malformed("delta version")`, `Malformed("delta count")` or `LengthMismatch`.
    pub fn decode(bytes: &[u8]) -> Result<Self, MapError> {
        let mut r = Reader(bytes);
        let [magic] = r.take::<1>()?;
        if magic != MAGIC {
            return Err(MapError::Malformed("delta magic"));
        }
        let [version] = r.take::<1>()?;
        if version != VERSION {
            return Err(MapError::Malformed("delta version"));
        }
        let lens = u32::from_le_bytes(r.take()?);
        let seq = u64::from_le_bytes(r.take()?);
        let cell_count = u32::from_le_bytes(r.take()?);
        let value_count = u32::from_le_bytes(r.take()?);
        if cell_count != value_count {
            return Err(MapError::LengthMismatch);
        }
        let n = usize::try_from(cell_count).map_err(|_| MapError::Malformed("delta count"))?;
        let body = n.checked_mul(8).ok_or(MapError::Malformed("delta count"))?;
        match r.0.len().cmp(&body) {
            std::cmp::Ordering::Less => return Err(TRUNCATED),
            std::cmp::Ordering::Greater => return Err(MapError::Malformed("delta trailing bytes")),
            std::cmp::Ordering::Equal => {}
        }
        // The length check above guarantees every `take` below succeeds.
        let mut cells = Vec::with_capacity(n);
        for _ in 0..n {
            cells.push(u32::from_le_bytes(r.take()?));
        }
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(f32::from_bits(u32::from_le_bytes(r.take()?)));
        }
        Ok(Self {
            lens,
            seq,
            cells,
            values,
        })
    }

    /// Decodes one delta frame while enforcing `max_bytes` and `max_cells` caps before allocating.
    ///
    /// Returns [`MapError::OutOfRange`] when the raw frame exceeds `max_bytes` or the declared
    /// cell count exceeds `max_cells`; otherwise behaves identically to [`Self::decode`].
    pub fn decode_capped(
        bytes: &[u8],
        max_bytes: usize,
        max_cells: usize,
    ) -> Result<Self, MapError> {
        if bytes.len() > max_bytes {
            return Err(MapError::OutOfRange("delta frame bytes"));
        }
        let mut r = Reader(bytes);
        let [magic] = r.take::<1>()?;
        if magic != MAGIC {
            return Err(MapError::Malformed("delta magic"));
        }
        let [version] = r.take::<1>()?;
        if version != VERSION {
            return Err(MapError::Malformed("delta version"));
        }
        let _lens = u32::from_le_bytes(r.take()?);
        let _seq = u64::from_le_bytes(r.take()?);
        let cell_count = u32::from_le_bytes(r.take()?);
        let value_count = u32::from_le_bytes(r.take()?);
        if cell_count != value_count {
            return Err(MapError::LengthMismatch);
        }
        let n = usize::try_from(cell_count).map_err(|_| MapError::Malformed("delta count"))?;
        if n > max_cells {
            return Err(MapError::OutOfRange("delta cell count"));
        }
        Self::decode(bytes)
    }
}

#[cfg(test)]
#[path = "delta_wire_tests.rs"]
mod tests;
