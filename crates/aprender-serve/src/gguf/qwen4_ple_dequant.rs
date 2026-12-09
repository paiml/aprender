//! QWEN4-001 P1 (#8264): zero-copy quantized PLE row dequantizer.
//!
//! The Qwen4 per-layer token embedding (`per_layer_token_embd.weight`) is far
//! too large to materialize as fp32. This module gathers only the rows a batch
//! needs, dequantizing each one straight out of the file bytes (typically a
//! memory map) with no full-table allocation.
//!
//! Supported storage formats: `F32`, `Q8_0`, `Q4_K`, `IQ4_NL`. Every other GGUF
//! type is refused by name. The Q8_0, Q4_K and IQ4_NL math is the existing
//! [`crate::quantize::dequantize_q8_0`] / [`crate::quantize::dequantize_q4_k`] /
//! [`crate::quantize::iq4_nl::dequantize_iq4_nl`]; nothing is duplicated here.

use crate::error::{RealizarError, Result};
use crate::quantize::iq4_nl::{
    dequantize_iq4_nl, GGML_TYPE_IQ4_NL, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS,
};
use crate::quantize::{dequantize_q4_k, dequantize_q8_0};

use super::types::{GgmlType, GGUF_TYPE_F32, GGUF_TYPE_Q4_K, GGUF_TYPE_Q8_0};

/// Geometry of a quantized PLE table stored contiguously in a GGUF file.
///
/// Row `r` occupies bytes `file_offset + r * row_bytes .. + row_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleTableLayout {
    /// Byte offset of row 0 within the file.
    pub file_offset: u64,
    /// Number of rows (the vocabulary size).
    pub vocab_rows: u64,
    /// Values per row.
    pub hidden_dim: usize,
    /// GGUF tensor type id: `GGUF_TYPE_F32`, `GGUF_TYPE_Q8_0` or `GGUF_TYPE_Q4_K`.
    pub qtype: u32,
    /// Stored bytes per row.
    pub row_bytes: usize,
}

/// Values per block and bytes per block for a supported PLE format.
const fn block_geometry(qtype: u32) -> Option<(usize, usize)> {
    match qtype {
        GGUF_TYPE_F32 => Some((1, 4)),
        GGUF_TYPE_Q8_0 => Some((32, 34)),
        GGUF_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_IQ4_NL => Some((IQ4_NL_BLOCK_ELEMS, IQ4_NL_BLOCK_BYTES)),
        _ => None,
    }
}

fn unsupported_qtype(qtype: u32) -> RealizarError {
    let name =
        GgmlType::from_id(qtype).map_or_else(|| format!("id {qtype}"), |t| t.as_str().to_string());
    RealizarError::UnsupportedOperation {
        operation: "qwen4 PLE dequant".to_string(),
        reason: format!("qtype {name} is not one of F32, Q8_0, Q4_K, IQ4_NL"),
    }
}

fn geometry(qtype: u32) -> Result<(usize, usize)> {
    block_geometry(qtype).ok_or_else(|| unsupported_qtype(qtype))
}

fn invalid(reason: impl Into<String>) -> RealizarError {
    RealizarError::InvalidShape {
        reason: reason.into(),
    }
}

/// Stored bytes of one row, after validating `hidden_dim` and `qtype`.
fn row_bytes_for(hidden_dim: usize, qtype: u32) -> Result<usize> {
    if hidden_dim == 0 {
        return Err(invalid("PLE hidden_dim must be > 0"));
    }
    let (block, block_bytes) = geometry(qtype)?;
    if !hidden_dim.is_multiple_of(block) {
        return Err(invalid(format!(
            "PLE hidden_dim {hidden_dim} is not a multiple of the {block}-value block of qtype {qtype}"
        )));
    }
    (hidden_dim / block)
        .checked_mul(block_bytes)
        .ok_or_else(|| invalid("PLE row byte length overflows"))
}

impl PleTableLayout {
    /// Validate and build a layout.
    ///
    /// # Errors
    /// Refuses `vocab_rows == 0`, `hidden_dim == 0`, a `qtype` other than
    /// `F32`/`Q8_0`/`Q4_K`, a `hidden_dim` not divisible by the block size, and
    /// any overflow in the table's byte length or end offset.
    pub fn new(file_offset: u64, vocab_rows: u64, hidden_dim: usize, qtype: u32) -> Result<Self> {
        if vocab_rows == 0 {
            return Err(invalid("PLE vocab_rows must be > 0"));
        }
        let row_bytes = row_bytes_for(hidden_dim, qtype)?;
        let layout = Self {
            file_offset,
            vocab_rows,
            hidden_dim,
            qtype,
            row_bytes,
        };
        let total = layout.total_bytes()?;
        file_offset
            .checked_add(total)
            .ok_or_else(|| invalid("PLE file_offset + table bytes overflows u64"))?;
        Ok(layout)
    }

    /// Total stored bytes of the table (`vocab_rows * row_bytes`), checked.
    ///
    /// # Errors
    /// Returns an error if the product overflows `u64`.
    pub fn total_bytes(&self) -> Result<u64> {
        let row = u64::try_from(self.row_bytes)
            .map_err(|_| invalid("PLE row byte length does not fit u64"))?;
        self.vocab_rows
            .checked_mul(row)
            .ok_or_else(|| invalid("PLE table byte length overflows u64"))
    }

    /// Zero-copy view of one stored row inside `file_bytes`.
    ///
    /// # Errors
    /// Refuses `row_index >= vocab_rows`, and any row that does not lie
    /// entirely inside `file_bytes` (a truncated file).
    pub fn row_slice<'a>(&self, file_bytes: &'a [u8], row_index: u64) -> Result<&'a [u8]> {
        if row_index >= self.vocab_rows {
            return Err(invalid(format!(
                "PLE row {row_index} is out of range for vocab_rows {}",
                self.vocab_rows
            )));
        }
        let row = u64::try_from(self.row_bytes)
            .map_err(|_| invalid("PLE row byte length does not fit u64"))?;
        let start = row_index
            .checked_mul(row)
            .and_then(|o| o.checked_add(self.file_offset))
            .ok_or_else(|| invalid("PLE row offset overflows u64"))?;
        let end = start
            .checked_add(row)
            .ok_or_else(|| invalid("PLE row end overflows u64"))?;
        let start = usize::try_from(start).map_err(|_| invalid("PLE row start exceeds usize"))?;
        let end = usize::try_from(end).map_err(|_| invalid("PLE row end exceeds usize"))?;
        file_bytes.get(start..end).ok_or_else(|| {
            invalid(format!(
                "PLE row {row_index} spans bytes {start}..{end} but the file is {} bytes",
                file_bytes.len()
            ))
        })
    }
}

/// Dequantize one stored row to `hidden_dim` fp32 values.
///
/// # Errors
/// Refuses an unsupported `qtype` (by name), a zero or misaligned
/// `hidden_dim`, and a `row_bytes` whose length is not exactly one row.
pub fn dequantize_ple_row(qtype: u32, hidden_dim: usize, row_bytes: &[u8]) -> Result<Vec<f32>> {
    let expected = row_bytes_for(hidden_dim, qtype)?;
    if row_bytes.len() != expected {
        return Err(invalid(format!(
            "PLE row for qtype {qtype} has {} bytes, expected {expected}",
            row_bytes.len()
        )));
    }
    match qtype {
        GGUF_TYPE_F32 => Ok(row_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        GGUF_TYPE_Q8_0 => dequantize_q8_0(row_bytes),
        GGUF_TYPE_Q4_K => dequantize_q4_k(row_bytes),
        GGML_TYPE_IQ4_NL => dequantize_iq4_nl(row_bytes),
        other => Err(unsupported_qtype(other)),
    }
}

/// Gather the requested rows as fp32, in the order given.
///
/// Only the requested rows are read and dequantized; the table is never
/// materialized. An empty `row_indices` returns an empty `Vec`.
///
/// # Errors
/// Propagates the first row that is out of range or outside `file_bytes`.
pub fn gather_ple_rows(
    layout: &PleTableLayout,
    file_bytes: &[u8],
    row_indices: &[u64],
) -> Result<Vec<f32>> {
    let capacity = row_indices
        .len()
        .checked_mul(layout.hidden_dim)
        .ok_or_else(|| invalid("PLE gather output length overflows usize"))?;
    let mut out = Vec::with_capacity(capacity);
    for &row_index in row_indices {
        let bytes = layout.row_slice(file_bytes, row_index)?;
        out.extend(dequantize_ple_row(layout.qtype, layout.hidden_dim, bytes)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_row(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn q8_block(scale: f32, quants: &[i8; 32]) -> Vec<u8> {
        let mut b = half::f16::from_f32(scale).to_le_bytes().to_vec();
        b.extend(quants.iter().map(|q| q.to_le_bytes()[0]));
        b
    }

    /// One Q4_K super-block: d, dmin = 0, scales[0..4] = 1 (the rest 0), and
    /// every quant byte `qs_byte` (low nibble to the first 32 values of each
    /// 64-value chunk, high nibble to the next 32).
    fn q4k_row(d: f32, qs_byte: u8) -> Vec<u8> {
        let mut b = half::f16::from_f32(d).to_le_bytes().to_vec();
        b.extend(half::f16::from_f32(0.0).to_le_bytes());
        let mut scales = [0u8; 12];
        scales[..4].fill(1);
        b.extend(scales);
        b.extend([qs_byte; 128]);
        b
    }

    /// Expected values of `q4k_row(d, 0x21)`: low nibble 1, high nibble 2,
    /// only sub-blocks 0..4 (the first 128 values) carry a non-zero scale.
    fn q4k_expected(d: f32) -> Vec<f32> {
        (0..256usize)
            .map(|i| {
                if i / 32 < 4 {
                    let nib = if i % 64 < 32 { 1.0 } else { 2.0 };
                    d * nib
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn with_prefix(prefix: usize, body: &[u8]) -> Vec<u8> {
        let mut f = vec![0xABu8; prefix];
        f.extend_from_slice(body);
        f
    }

    fn assert_gather_matches_single_rows(
        layout: &PleTableLayout,
        file: &[u8],
        rows: &[u64],
    ) -> Result<()> {
        let mut expected = Vec::new();
        for &r in rows {
            let bytes = layout.row_slice(file, r)?;
            expected.extend(dequantize_ple_row(layout.qtype, layout.hidden_dim, bytes)?);
        }
        let got = gather_ple_rows(layout, file, rows)?;
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let exp_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, exp_bits);
        assert_eq!(got.len(), rows.len() * layout.hidden_dim);
        Ok(())
    }

    #[test]
    fn f32_rows_round_trip_with_nonzero_offset() -> Result<()> {
        let layout = PleTableLayout::new(64, 3, 4, GGUF_TYPE_F32)?;
        let body = [
            f32_row(&[1.0, 2.0, 3.0, 4.0]),
            f32_row(&[5.0, 6.0, 7.0, 8.0]),
            f32_row(&[-1.5, 0.0, 9.25, -4.0]),
        ]
        .concat();
        let file = with_prefix(64, &body);
        let bytes = layout.row_slice(&file, 1)?;
        assert_eq!(
            dequantize_ple_row(GGUF_TYPE_F32, 4, bytes)?,
            vec![5.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(layout.total_bytes()?, 48);
        Ok(())
    }

    #[test]
    fn q8_0_rows_exact_values_with_nonzero_offset() -> Result<()> {
        let layout = PleTableLayout::new(64, 2, 64, GGUF_TYPE_Q8_0)?;
        let a: [i8; 32] = std::array::from_fn(|i| i as i8);
        let b: [i8; 32] = std::array::from_fn(|i| (i as i8) - 16);
        let row0 = [q8_block(0.5, &a), q8_block(0.25, &b)].concat();
        let row1 = [q8_block(1.0, &[-1i8; 32]), q8_block(2.0, &[3i8; 32])].concat();
        let file = with_prefix(64, &[row0, row1].concat());

        let expected0: Vec<f32> = a
            .iter()
            .map(|&q| 0.5 * f32::from(q))
            .chain(b.iter().map(|&q| 0.25 * f32::from(q)))
            .collect();
        let got0 = dequantize_ple_row(GGUF_TYPE_Q8_0, 64, layout.row_slice(&file, 0)?)?;
        assert_eq!(got0, expected0);

        let got1 = dequantize_ple_row(GGUF_TYPE_Q8_0, 64, layout.row_slice(&file, 1)?)?;
        assert!(got1[..32].iter().all(|&v| v == -1.0));
        assert!(got1[32..].iter().all(|&v| v == 6.0));
        Ok(())
    }

    #[test]
    fn q4_k_rows_exact_values_with_nonzero_offset() -> Result<()> {
        let layout = PleTableLayout::new(64, 2, 256, GGUF_TYPE_Q4_K)?;
        let file = with_prefix(64, &[q4k_row(1.0, 0x21), q4k_row(0.5, 0x21)].concat());
        let got0 = dequantize_ple_row(GGUF_TYPE_Q4_K, 256, layout.row_slice(&file, 0)?)?;
        assert_eq!(got0, q4k_expected(1.0));
        let got1 = dequantize_ple_row(GGUF_TYPE_Q4_K, 256, layout.row_slice(&file, 1)?)?;
        assert_eq!(got1, q4k_expected(0.5));
        Ok(())
    }

    #[test]
    fn gather_out_of_order_and_repeated_matches_single_rows_f32() -> Result<()> {
        let layout = PleTableLayout::new(64, 3, 4, GGUF_TYPE_F32)?;
        let body = [
            f32_row(&[1.0, 2.0, 3.0, 4.0]),
            f32_row(&[5.0, 6.0, 7.0, 8.0]),
            f32_row(&[-1.5, 0.0, 9.25, -4.0]),
        ]
        .concat();
        let file = with_prefix(64, &body);
        assert_gather_matches_single_rows(&layout, &file, &[2, 0, 2, 1])?;
        let gathered = gather_ple_rows(&layout, &file, &[2, 0, 2, 1])?;
        assert_eq!(&gathered[..4], &[-1.5, 0.0, 9.25, -4.0]);
        assert_eq!(&gathered[4..8], &[1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    fn gather_out_of_order_and_repeated_matches_single_rows_q8_0_and_q4_k() -> Result<()> {
        let q8 = PleTableLayout::new(64, 3, 32, GGUF_TYPE_Q8_0)?;
        let q8_rows: Vec<u8> = (0..3i8)
            .flat_map(|r| {
                let quants: [i8; 32] = std::array::from_fn(|i| i as i8 - r);
                q8_block(0.125 * f32::from(r + 1), &quants)
            })
            .collect();
        let q8_file = with_prefix(64, &q8_rows);
        assert_gather_matches_single_rows(&q8, &q8_file, &[1, 2, 1, 0, 0])?;

        let q4 = PleTableLayout::new(64, 2, 256, GGUF_TYPE_Q4_K)?;
        let q4_file = with_prefix(64, &[q4k_row(1.0, 0x21), q4k_row(0.5, 0x21)].concat());
        assert_gather_matches_single_rows(&q4, &q4_file, &[1, 0, 1])?;
        Ok(())
    }

    /// One IQ4_NL block: f16 scale (LE bytes) then 16 packed nibble bytes.
    fn iq4_nl_block(scale_le: [u8; 2], qs_byte: u8) -> Vec<u8> {
        let mut b = scale_le.to_vec();
        b.extend([qs_byte; 16]);
        b
    }

    #[test]
    fn iq4_nl_block_hand_computed_values() -> Result<()> {
        // Scale d = f16(0.5): sign 0, biased exponent 14, mantissa 0 => 0x3800,
        // stored little-endian as [0x00, 0x38].
        // Non-linear table (kvalues_iq4nl, indices 0..=15):
        //   [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        // Byte j: low nibble -> output j, high nibble -> output j + 16.
        let mut block = vec![0x00u8, 0x38];
        let mut qs = [0x88u8; 16];
        qs[0] = 0x3A; // lo 0xA = index 10 -> 25 ; hi 0x3 = index 3 -> -65
        qs[15] = 0xF0; // lo 0x0 = index 0 -> -127 ; hi 0xF = index 15 -> 113
        block.extend_from_slice(&qs);
        let got = dequantize_ple_row(GGML_TYPE_IQ4_NL, 32, &block)?;
        // out[0]  = 0.5 * 25   = 12.5
        // out[16] = 0.5 * -65  = -32.5
        // out[15] = 0.5 * -127 = -63.5
        // out[31] = 0.5 * 113  = 56.5
        // j in 1..=14: lo and hi both index 8 -> 0.5 * 1 = 0.5 at j and j + 16.
        let mut expected = vec![0.5f32; 32];
        expected[0] = 12.5;
        expected[16] = -32.5;
        expected[15] = -63.5;
        expected[31] = 56.5;
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn iq4_nl_gather_out_of_order_matches_single_rows() -> Result<()> {
        // 64 values per row = two IQ4_NL blocks = 36 bytes per row.
        let layout = PleTableLayout::new(64, 2, 64, GGML_TYPE_IQ4_NL)?;
        let row0 = [
            iq4_nl_block([0x00, 0x38], 0x3A),
            iq4_nl_block([0x00, 0x3C], 0x88),
        ]
        .concat();
        let row1 = [
            iq4_nl_block([0x00, 0x3C], 0xF0),
            iq4_nl_block([0x00, 0x38], 0x21),
        ]
        .concat();
        let file = with_prefix(64, &[row0, row1].concat());
        assert_gather_matches_single_rows(&layout, &file, &[1, 0, 1])?;
        // Row 1 block 0 is scale 1.0 with every byte 0xF0: index 0 (-127) on
        // outputs 0..16 and index 15 (113) on outputs 16..32.
        let got = gather_ple_rows(&layout, &file, &[1])?;
        assert!(got[..16].iter().all(|&v| v == -127.0));
        assert!(got[16..32].iter().all(|&v| v == 113.0));
        Ok(())
    }

    #[test]
    fn iq4_nl_partial_block_bytes_are_refused_by_name() {
        // 17 and 19 bytes are not one 18-byte IQ4_NL block; 18 is.
        for len in [17usize, 19] {
            let err = dequantize_ple_row(GGML_TYPE_IQ4_NL, 32, &vec![0u8; len])
                .expect_err("a partial IQ4_NL block must be refused");
            assert!(err.to_string().contains("expected 18"), "{err}");
        }
        let row = dequantize_ple_row(GGML_TYPE_IQ4_NL, 32, &[0u8; 18])
            .expect("one full 18-byte IQ4_NL block is a valid 32-value row");
        assert_eq!(row, vec![0.0f32; 32]);
    }

    #[test]
    fn iq4_nl_hidden_dim_not_multiple_of_32_is_refused_by_name() {
        // 48 values is 1.5 IQ4_NL blocks. The 18-byte input is exactly one
        // block, so the byte length alone would accept it when hidden_dim is
        // floor-divided: only the multiple-of-32 rule can refuse this row.
        let err = PleTableLayout::new(0, 1, 48, GGML_TYPE_IQ4_NL)
            .expect_err("hidden_dim 48 is not a multiple of the 32-value IQ4_NL block");
        assert!(err.to_string().contains("32-value block"), "{err}");
        let err = dequantize_ple_row(GGML_TYPE_IQ4_NL, 48, &[0u8; 18])
            .expect_err("a 48-value IQ4_NL row must be refused before decoding");
        assert!(err.to_string().contains("32-value block"), "{err}");
        let ok = PleTableLayout::new(0, 1, 64, GGML_TYPE_IQ4_NL)
            .expect("64 values is two IQ4_NL blocks");
        assert_eq!(ok.row_bytes, 36);
    }

    #[test]
    fn gather_empty_indices_returns_empty() -> Result<()> {
        let layout = PleTableLayout::new(0, 1, 4, GGUF_TYPE_F32)?;
        let file = f32_row(&[1.0, 2.0, 3.0, 4.0]);
        assert!(gather_ple_rows(&layout, &file, &[])?.is_empty());
        Ok(())
    }

    #[test]
    fn gather_reads_only_requested_rows_from_a_sparse_buffer() -> Result<()> {
        // A table of 10^12 rows whose byte length would be ~34 TB. The file
        // holds only rows 0 and 1 (plus a 64-byte prefix): gather must touch
        // just those, never the full table.
        let layout = PleTableLayout::new(64, 1_000_000_000_000, 32, GGUF_TYPE_Q8_0)?;
        assert_eq!(layout.total_bytes()?, 34_000_000_000_000);
        let rows = [q8_block(1.0, &[7i8; 32]), q8_block(2.0, &[-2i8; 32])].concat();
        let file = with_prefix(64, &rows);
        let got = gather_ple_rows(&layout, &file, &[1, 0])?;
        assert!(got[..32].iter().all(|&v| v == -4.0));
        assert!(got[32..].iter().all(|&v| v == 7.0));
        // Row 2 is not in the buffer: refused, not zero-filled.
        assert!(gather_ple_rows(&layout, &file, &[2]).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_qtype_is_refused_by_name() {
        // IQ1_S (ggml id 19) and Q4_2 (ggml id 4) are not PLE formats.
        let iq1s = PleTableLayout::new(0, 1, 256, 19);
        assert!(matches!(
            iq1s,
            Err(RealizarError::UnsupportedOperation { .. })
        ));
        assert!(iq1s.err().is_some_and(|e| e.to_string().contains("IQ1_S")));
        assert!(PleTableLayout::new(0, 1, 32, 4).is_err());
        assert!(dequantize_ple_row(19, 256, &[0u8; 64]).is_err());
    }

    #[test]
    fn zero_vocab_rows_is_refused() {
        assert!(PleTableLayout::new(0, 0, 32, GGUF_TYPE_Q8_0).is_err());
    }

    #[test]
    fn zero_hidden_dim_is_refused() {
        assert!(PleTableLayout::new(0, 1, 0, GGUF_TYPE_F32).is_err());
        assert!(dequantize_ple_row(GGUF_TYPE_F32, 0, &[]).is_err());
    }

    #[test]
    fn misaligned_hidden_dim_is_refused() {
        assert!(PleTableLayout::new(0, 1, 33, GGUF_TYPE_Q8_0).is_err());
        assert!(PleTableLayout::new(0, 1, 128, GGUF_TYPE_Q4_K).is_err());
        assert!(PleTableLayout::new(0, 1, 256, GGUF_TYPE_Q4_K).is_ok());
        assert!(PleTableLayout::new(0, 1, 32, GGUF_TYPE_Q8_0).is_ok());
    }

    #[test]
    fn wrong_row_byte_length_is_refused() {
        // An F32 row of 4 values is 16 bytes; 3 bytes is refused by name.
        let err = dequantize_ple_row(GGUF_TYPE_F32, 4, &[0u8; 3])
            .expect_err("3 bytes is not one F32 row of 4 values");
        assert!(
            err.to_string().contains("has 3 bytes, expected 16"),
            "{err}"
        );
        // A Q8_0 row of 32 values is one 34-byte block; 33 bytes is refused.
        let err = dequantize_ple_row(GGUF_TYPE_Q8_0, 32, &[0u8; 33])
            .expect_err("33 bytes is not one Q8_0 row of 32 values");
        assert!(
            err.to_string().contains("has 33 bytes, expected 34"),
            "{err}"
        );
        let row = dequantize_ple_row(GGUF_TYPE_Q8_0, 32, &[0u8; 34])
            .expect("34 bytes is one Q8_0 row of 32 values");
        assert_eq!(row, vec![0.0f32; 32]);
    }

    #[test]
    fn row_index_out_of_range_is_refused() -> Result<()> {
        let layout = PleTableLayout::new(0, 2, 4, GGUF_TYPE_F32)?;
        let file = vec![0u8; 32];
        assert!(layout.row_slice(&file, 1).is_ok());
        assert!(layout.row_slice(&file, 2).is_err());
        assert!(gather_ple_rows(&layout, &file, &[2]).is_err());
        Ok(())
    }

    #[test]
    fn truncated_file_is_refused() -> Result<()> {
        let layout = PleTableLayout::new(64, 2, 4, GGUF_TYPE_F32)?;
        // Prefix plus only one full row: row 1 runs past the end.
        let file = with_prefix(64, &[0u8; 16]);
        assert!(layout.row_slice(&file, 0).is_ok());
        assert!(layout.row_slice(&file, 1).is_err());
        assert!(layout.row_slice(&file[..60], 0).is_err());
        Ok(())
    }

    #[test]
    fn file_offset_overflow_is_refused() {
        // offset + one 34-byte Q8_0 row overflows u64.
        assert!(PleTableLayout::new(u64::MAX - 1, 1, 32, GGUF_TYPE_Q8_0).is_err());
    }

    #[test]
    fn table_byte_length_overflow_is_refused() {
        assert!(PleTableLayout::new(0, u64::MAX, 32, GGUF_TYPE_Q8_0).is_err());
    }
}
