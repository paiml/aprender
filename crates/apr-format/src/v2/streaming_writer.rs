//! Streaming v2 writer — constant-memory import for large models (issue #2231).
//!
//! Formerly `include!`d into `v2/mod.rs`; now a real module. The
//! `AprV2StreamingWriter` struct lives here next to its `impl` (private fields).
//! f16 conversion routes through [`crate::f16`] (IEEE round-to-nearest-even,
//! `half` crate), NOT `trueno::f32_to_f16`.

use super::{
    align_64, AprV2Flags, AprV2Header, AprV2Metadata, TensorDType, TensorIndexEntry, V2FormatError,
    HEADER_SIZE_V2,
};
use crate::crc32::Crc32;
use crate::f16::f32_to_f16;
use std::io::{Read, Write};

/// Streaming APR v2 writer — writes tensors to disk incrementally (realizar#136).
///
/// Unlike `AprV2Writer` which accumulates all tensor data in RAM,
/// this writer streams tensor data to a temp file, keeping only the
/// index entries (~KB) in memory. Peak RAM = largest single tensor.
///
/// # Architecture
///
/// 1. Tensor data written to temp file in insertion order, 64B aligned
/// 2. Index entries (name, dtype, shape, offset, size) accumulated in Vec (~KB)
/// 3. `finalize()` writes: header + metadata + index, then copies data from temp file
///
/// Index entries are sorted by name during `finalize()` (APR v2 contract).
/// Data in the temp file stays in insertion order; index offsets point correctly.
#[allow(missing_debug_implementations)]
pub struct AprV2StreamingWriter {
    header: AprV2Header,
    metadata: AprV2Metadata,
    /// Index entries only — tensor data is on disk
    index_entries: Vec<TensorIndexEntry>,
    /// Temp file for tensor data
    data_writer: std::io::BufWriter<std::fs::File>,
    /// Current offset in the data section
    data_offset: u64,
}

impl AprV2StreamingWriter {
    /// Create a new streaming writer.
    ///
    /// # Errors
    ///
    /// Returns error if the temp file cannot be created.
    pub fn new(metadata: AprV2Metadata) -> Result<Self, V2FormatError> {
        let mut header = AprV2Header::new();
        header.flags = header.flags.with(AprV2Flags::LAYOUT_ROW_MAJOR);

        let data_file = tempfile::tempfile()
            .map_err(|e| V2FormatError::IoError(format!("Failed to create temp file: {e}")))?;

        Ok(Self {
            header,
            metadata,
            index_entries: Vec::new(),
            data_writer: std::io::BufWriter::new(data_file),
            data_offset: 0,
        })
    }

    /// Add a tensor, writing its data to the temp file immediately.
    ///
    /// Only the index entry (~100 bytes) is kept in memory.
    /// The `data` slice can be dropped after this call returns.
    ///
    /// # Errors
    ///
    /// Returns error if writing to the temp file fails.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: TensorDType,
        shape: Vec<usize>,
        data: &[u8],
    ) -> Result<(), V2FormatError> {
        let entry = TensorIndexEntry::new(name, dtype, shape, self.data_offset, data.len() as u64);
        self.index_entries.push(entry);

        // Write data + 64-byte alignment padding
        self.data_writer
            .write_all(data)
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;

        let padded_size = align_64(data.len());
        let padding = padded_size - data.len();
        if padding > 0 {
            self.data_writer
                .write_all(&vec![0u8; padding])
                .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        }

        self.data_offset += padded_size as u64;
        Ok(())
    }

    /// An f32 input must hold exactly the values its shape names. `[]` is a
    /// scalar; an overflowing element count fails.
    fn check_elements(name: &str, shape: &[usize], len: usize) -> Result<(), V2FormatError> {
        if shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) == Some(len) {
            return Ok(());
        }
        Err(V2FormatError::InvalidTensorIndex(format!(
            "{name}: {len} values do not fill shape {shape:?}"
        )))
    }

    /// Add f32 tensor (streaming).
    ///
    /// # Errors
    ///
    /// Returns error if `data` does not fill `shape`, or writing fails.
    pub fn add_f32_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<(), V2FormatError> {
        let name = name.into();
        Self::check_elements(&name, &shape, data.len())?;
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.add_tensor(name, TensorDType::F32, shape, &bytes)
    }

    /// Add raw BF16/F16 bytes directly (zero conversion, streaming).
    ///
    /// # Errors
    ///
    /// Returns error if writing fails.
    pub fn add_raw_f16_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[u8],
        is_bf16: bool,
    ) -> Result<(), V2FormatError> {
        let dtype = if is_bf16 {
            TensorDType::BF16
        } else {
            TensorDType::F16
        };
        // Payload must be exactly product(shape) * 2 bytes; short, odd or overflowing fails.
        let name = name.into();
        let expected = shape.iter().try_fold(2usize, |a, &d| a.checked_mul(d));
        if expected != Some(data.len()) {
            return Err(V2FormatError::InvalidTensorIndex(format!(
                "{name}: {} payload bytes, shape {shape:?} needs {expected:?}",
                data.len()
            )));
        }
        self.add_tensor(name, dtype, shape, data)
    }

    /// Add f16 tensor (converts f32 → f16, streaming).
    ///
    /// GH-478: Enables streaming quantization for sharded imports.
    ///
    /// # Errors
    ///
    /// Returns error if `data` does not fill `shape`, or writing fails.
    pub fn add_f16_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<(), V2FormatError> {
        let name = name.into();
        Self::check_elements(&name, &shape, data.len())?;
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|&f| f32_to_f16(f).to_le_bytes())
            .collect();
        self.add_tensor(name, TensorDType::F16, shape, &bytes)
    }

    /// Add Q8 tensor (8-bit symmetric quantization, streaming).
    ///
    /// GH-478: Enables streaming quantization for sharded imports.
    /// Format: [scale: f32 (4 bytes)] + [quantized: i8 × n]
    ///
    /// # Errors
    ///
    /// Returns error if `data` does not fill `shape`, or writing fails.
    pub fn add_q8_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<(), V2FormatError> {
        let name = name.into();
        Self::check_elements(&name, &shape, data.len())?;
        if data.is_empty() {
            return self.add_tensor(name, TensorDType::AprQ8, shape, &[]);
        }
        let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        let mut bytes = Vec::with_capacity(4 + data.len());
        bytes.extend_from_slice(&scale.to_le_bytes());
        for &v in data {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
        }
        self.add_tensor(name, TensorDType::AprQ8, shape, &bytes)
    }

    /// Add Q4 tensor (4-bit symmetric quantization, block-wise, streaming).
    ///
    /// GH-478: Enables streaming quantization for sharded imports.
    /// Format: For each block of 32 values:
    ///   [block_scale: f16 (2 bytes)] + [packed nibbles: 16 bytes]
    ///
    /// # Errors
    ///
    /// Returns error if `data` does not fill `shape`, or writing fails.
    pub fn add_q4_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<(), V2FormatError> {
        const BLOCK_SIZE: usize = 32;
        let name = name.into();
        Self::check_elements(&name, &shape, data.len())?;
        if data.is_empty() {
            return self.add_tensor(name, TensorDType::AprQ4, shape, &[]);
        }
        let num_blocks = data.len().div_ceil(BLOCK_SIZE);
        let mut bytes = Vec::with_capacity(num_blocks * 18);
        for block_start in (0..data.len()).step_by(BLOCK_SIZE) {
            let block_end = (block_start + BLOCK_SIZE).min(data.len());
            let block = &data[block_start..block_end];
            let max_abs = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
            bytes.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            let mut packed_buf = [0u8; 16];
            let mut packed_idx = 0;
            for (i, &v) in block.iter().enumerate() {
                let q = (v / scale).round().clamp(-8.0, 7.0) as i8;
                let nibble = ((q + 8) as u8) & 0x0F;
                if i % 2 == 0 {
                    packed_buf[packed_idx] = nibble;
                } else {
                    packed_buf[packed_idx] |= nibble << 4;
                    packed_idx += 1;
                }
            }
            bytes.extend_from_slice(&packed_buf);
        }
        self.add_tensor(name, TensorDType::AprQ4, shape, &bytes)
    }

    /// Add raw Q4_K tensor (GGUF-compatible super-block format, streaming).
    ///
    /// GH-478: Enables streaming quantization for sharded imports.
    ///
    /// # Errors
    ///
    /// Returns error if writing fails.
    pub fn add_q4k_raw_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        raw_data: &[u8],
    ) -> Result<(), V2FormatError> {
        self.add_tensor(name, TensorDType::Q4K, shape, raw_data)
    }

    /// Number of tensors added so far.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.index_entries.len()
    }

    /// Total bytes of tensor data written to temp file.
    #[must_use]
    pub fn data_bytes_written(&self) -> u64 {
        self.data_offset
    }

    /// Finalize and write the complete APR v2 file.
    ///
    /// Writes header + metadata + tensor index + tensor data (streamed from temp file).
    /// The temp file is consumed and deleted automatically.
    ///
    /// # Errors
    ///
    /// Returns error if assembly or writing fails.
    pub fn finalize(mut self, output_path: &std::path::Path) -> Result<(), V2FormatError> {
        use std::io::{BufWriter, Seek, SeekFrom};

        // Serialize metadata
        let metadata_bytes = self.metadata.to_json()?;
        let metadata_padded_size = align_64(metadata_bytes.len());

        // Sort index entries by name (APR v2 contract — readers enforce sorted order).
        // Offsets are preserved from insertion time — they point to correct data positions
        // in the temp file regardless of index order.
        self.index_entries.sort_by(|a, b| a.name.cmp(&b.name));

        // Build tensor index bytes
        let mut tensor_index_bytes = Vec::new();
        for entry in &self.index_entries {
            tensor_index_bytes.extend_from_slice(&entry.to_bytes());
        }
        let tensor_index_padded_size = align_64(tensor_index_bytes.len());

        // Calculate section offsets
        let metadata_offset = HEADER_SIZE_V2;
        let tensor_index_offset = metadata_offset + metadata_padded_size;
        let data_section_offset = tensor_index_offset + tensor_index_padded_size;

        // Update header
        self.header.tensor_count = self.index_entries.len() as u32;
        self.header.metadata_offset = metadata_offset as u64;
        self.header.metadata_size = metadata_bytes.len() as u32;
        self.header.tensor_index_offset = tensor_index_offset as u64;
        self.header.data_offset = data_section_offset as u64;
        self.header.update_checksum();

        // Flush and rewind temp data file
        self.data_writer
            .flush()
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        let mut data_file = self
            .data_writer
            .into_inner()
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        data_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;

        // Write output file
        let out_file = std::fs::File::create(output_path).map_err(|e| {
            V2FormatError::IoError(format!("Failed to create {}: {e}", output_path.display()))
        })?;
        // The footer is a CRC32 of everything before it, taken as the bytes go out so the
        // finished file is not read back.
        let mut out = Crc32Writer {
            inner: BufWriter::new(out_file),
            crc: Crc32::new(),
        };

        // Header
        out.write_all(&self.header.to_bytes())
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;

        // Metadata (padded)
        out.write_all(&metadata_bytes)
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        let metadata_pad = metadata_padded_size - metadata_bytes.len();
        if metadata_pad > 0 {
            out.write_all(&vec![0u8; metadata_pad])
                .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        }

        // Tensor index (padded)
        out.write_all(&tensor_index_bytes)
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        let index_pad = tensor_index_padded_size - tensor_index_bytes.len();
        if index_pad > 0 {
            out.write_all(&vec![0u8; index_pad])
                .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        }

        // Tensor data — stream from temp file in 256KB chunks
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = data_file
                .read(&mut buf)
                .map_err(|e| V2FormatError::IoError(e.to_string()))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        }

        let Crc32Writer {
            inner: mut out,
            crc,
        } = out;
        out.write_all(&crc.finalize().to_le_bytes())
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;
        out.flush()
            .map_err(|e| V2FormatError::IoError(e.to_string()))?;

        Ok(())
    }
}

/// Passes writes on and keeps the CRC32 of what was accepted.
struct Crc32Writer<W> {
    inner: W,
    crc: Crc32,
}

impl<W: Write> Write for Crc32Writer<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.crc.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod footer_tests {
    use super::*;

    /// The footer the old code appended: the CRC32 of the file as read back from disk.
    #[test]
    fn footer_is_the_crc_of_the_file_before_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("m.apr");
        // None, one empty, and sizes around the 64-byte pad and the 256 KiB copy buffer.
        let cases: [&[usize]; 5] = [
            &[],
            &[0],
            &[1, 63, 64, 65],
            &[262_143, 262_144, 262_145],
            &[700_001],
        ];
        for sizes in cases {
            let mut w = AprV2StreamingWriter::new(AprV2Metadata::default()).expect("temp file");
            for (i, &size) in sizes.iter().enumerate() {
                let data: Vec<u8> = (0..size).map(|b| (b * 7 + i) as u8).collect();
                w.add_tensor(format!("t{i}"), TensorDType::AprQ8, vec![size], &data)
                    .expect("add");
            }
            w.finalize(&path).expect("finalize");
            let file = std::fs::read(&path).expect("read back");
            let (body, footer) = file.split_last_chunk::<4>().expect("footer");
            assert_eq!(
                u32::from_le_bytes(*footer),
                crate::crc32::crc32(body),
                "tensor sizes {sizes:?}"
            );
            crate::v2::AprV2Reader::from_bytes(&file).expect("parses");
        }
    }

    /// `write` may accept part of a buffer; only that part may enter the checksum.
    #[test]
    fn crc32_writer_counts_only_accepted_bytes() {
        struct Short(Vec<u8>);
        impl Write for Short {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let n = buf.len().min(7);
                self.0.extend_from_slice(&buf[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let data: Vec<u8> = (0..=255).collect();
        let mut w = Crc32Writer {
            inner: Short(Vec::new()),
            crc: Crc32::new(),
        };
        w.write_all(&data).expect("write");
        assert_eq!(w.inner.0, data);
        assert_eq!(w.crc.finalize(), crate::crc32::crc32(&data));
    }
}

#[cfg(test)]
mod f16_raw_shape_tests {
    use super::*;

    #[test]
    fn add_raw_f16_tensor_rejects_payload_not_matching_shape() {
        // BF16 [4] needs 8 bytes: 2 (short) and 7 (odd) are corrupt; 8 is valid.
        // [usize::MAX, 2] overflows the element count and must be an error, not a panic.
        let cases: [(Vec<usize>, usize, bool); 4] = [
            (vec![4], 2, false),
            (vec![4], 7, false),
            (vec![4], 8, true),
            (vec![usize::MAX, 2], 8, false),
        ];
        for (shape, len, ok) in cases {
            let mut w = AprV2StreamingWriter::new(AprV2Metadata::default()).expect("temp file");
            let res = w.add_raw_f16_tensor("w", shape.clone(), &vec![0u8; len], true);
            assert_eq!(res.is_ok(), ok, "payload {len} bytes, shape {shape:?}");
        }
    }

    #[test]
    fn f32_input_adders_reject_element_count_not_matching_shape() {
        type Add =
            fn(&mut AprV2StreamingWriter, &str, Vec<usize>, &[f32]) -> Result<(), V2FormatError>;
        let adders: [(&str, Add); 4] = [
            ("f32", |w, n, s, d| w.add_f32_tensor(n, s, d)),
            ("f16", |w, n, s, d| w.add_f16_tensor(n, s, d)),
            ("q8", |w, n, s, d| w.add_q8_tensor(n, s, d)),
            ("q4", |w, n, s, d| w.add_q4_tensor(n, s, d)),
        ];
        // [2, 3] needs 6 values; a scalar [] needs 1; [0] needs none.
        // [usize::MAX, 2] overflows and must be an error, not a panic.
        let cases: [(Vec<usize>, usize, bool); 7] = [
            (vec![2, 3], 6, true),
            (vec![2, 3], 5, false),
            (vec![2, 3], 7, false),
            (vec![2, 3], 0, false),
            (vec![], 1, true),
            (vec![0], 0, true),
            (vec![usize::MAX, 2], 6, false),
        ];
        for (kind, add) in adders {
            for (shape, len, ok) in &cases {
                let mut w = AprV2StreamingWriter::new(AprV2Metadata::default()).expect("temp file");
                let res = add(&mut w, "w", shape.clone(), &vec![1.0f32; *len]);
                assert_eq!(res.is_ok(), *ok, "{kind}: {len} values, shape {shape:?}");
                assert_eq!(
                    w.tensor_count(),
                    usize::from(*ok),
                    "{kind}: a refusal writes nothing"
                );
            }
        }
    }
}
