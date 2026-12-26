//! Tensor-index entry impl, `TensorDType`, and 64-byte alignment utilities
//! (issue #2231). Formerly `include!`d into `v2/mod.rs`; now a real module.

use super::{TensorIndexEntry, V2FormatError, ALIGNMENT, MAX_TENSOR_NAME_LEN};

impl TensorIndexEntry {
    /// Create new tensor index entry
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dtype: TensorDType,
        shape: Vec<usize>,
        offset: u64,
        size: u64,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            offset,
            size,
        }
    }

    /// Calculate element count
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// This tensor's bytes inside `file`, the bytes of the whole container, whose data
    /// section starts at `data_offset`. `None` when the range is not inside `file`.
    ///
    /// FALSIFY-PARSE-001 / PMAT-822: data_offset + offset (u64) and start + size (usize)
    /// can both wrap for a crafted header, letting a wrapped `end <= len` check pass over
    /// an OOB region. Checked arithmetic + `slice::get` turn any overflow / past-EOF range
    /// into `None`.
    #[must_use]
    pub fn bytes_in<'a>(&self, file: &'a [u8], data_offset: u64) -> Option<&'a [u8]> {
        let start = usize::try_from(data_offset.checked_add(self.offset)?).ok()?;
        let end = start.checked_add(usize::try_from(self.size).ok()?)?;
        file.get(start..end)
    }

    /// Check that the stored byte count is the one this dtype and shape need.
    ///
    /// The shape and the size are separate fields of the file, so a damaged or crafted
    /// index can claim any shape for the bytes it has. The readers do not call this: such
    /// a file can still be listed. Whoever turns the bytes into values must.
    ///
    /// # Errors
    /// [`V2FormatError::InvalidTensorIndex`], naming the tensor, when they disagree.
    pub fn check_size(&self) -> Result<(), V2FormatError> {
        let needed = self.needed_sizes();
        if needed.is_some_and(|sizes| sizes.contains(&self.size)) {
            return Ok(());
        }
        let needs = needed.map_or_else(
            || "more bytes than a u64 can count".to_string(),
            |[size, _]| format!("{size} bytes"),
        );
        Err(V2FormatError::InvalidTensorIndex(format!(
            "tensor '{}' has {} bytes, but {} with shape {:?} needs {needs}",
            self.name, self.size, self.dtype, self.shape
        )))
    }

    /// The byte counts that fit the dtype and shape, `None` when they overflow. The two
    /// differ only for a matrix of K-quant blocks: blocks run over the whole buffer in a
    /// tensor taken from GGUF, and start anew in every row in one quantized here.
    fn needed_sizes(&self) -> Option<[u64; 2]> {
        let elements = self
            .shape
            .iter()
            .try_fold(1u64, |n, &dim| n.checked_mul(dim as u64))?;
        let block_bytes: u64 = match self.dtype {
            TensorDType::AprQ4 => {
                let size = elements.div_ceil(32).checked_mul(18)?;
                return Some([size, size]);
            }
            TensorDType::AprQ8 => {
                let scale = if elements == 0 { 0 } else { 4 };
                let size = elements.checked_add(scale)?;
                return Some([size, size]);
            }
            TensorDType::Q4K => 144,
            TensorDType::Q6K => 210,
            dense => {
                let size = elements.checked_mul(dense.bytes_per_element() as u64)?;
                return Some([size, size]);
            }
        };
        let whole = elements.div_ceil(256).checked_mul(block_bytes)?;
        let by_row = match self.shape[..] {
            [rows, cols] => (cols as u64)
                .div_ceil(256)
                .checked_mul(rows as u64)?
                .checked_mul(block_bytes)?,
            _ => whole,
        };
        Some([whole, by_row])
    }

    /// Serialize to bytes
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        // Name length (2 bytes) + name
        let name_bytes = self.name.as_bytes();
        let name_len = name_bytes.len().min(MAX_TENSOR_NAME_LEN) as u16;
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(&name_bytes[..name_len as usize]);

        // Dtype (1 byte)
        buf.push(self.dtype as u8);

        // Shape: ndim (1 byte) + dims (8 bytes each)
        let ndim = self.shape.len().min(8) as u8;
        buf.push(ndim);
        for &dim in self.shape.iter().take(8) {
            buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }

        // Offset (8 bytes)
        buf.extend_from_slice(&self.offset.to_le_bytes());

        // Size (8 bytes)
        buf.extend_from_slice(&self.size.to_le_bytes());

        buf
    }

    /// Deserialize from bytes
    ///
    /// # Errors
    /// Returns error if buffer is invalid.
    pub fn from_bytes(buf: &[u8]) -> Result<(Self, usize), V2FormatError> {
        if buf.len() < 4 {
            return Err(V2FormatError::InvalidTensorIndex(
                "buffer too small".to_string(),
            ));
        }

        let mut pos = 0;

        // Name length + name
        let name_len = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
        pos += 2;

        if buf.len() < pos + name_len + 18 {
            return Err(V2FormatError::InvalidTensorIndex(
                "buffer too small for name".to_string(),
            ));
        }

        let name = String::from_utf8_lossy(&buf[pos..pos + name_len]).to_string();
        pos += name_len;

        // Dtype
        let dtype = TensorDType::from_u8(buf[pos])
            .ok_or_else(|| V2FormatError::InvalidTensorIndex("invalid dtype".to_string()))?;
        pos += 1;

        // Shape
        let ndim = buf[pos] as usize;
        pos += 1;

        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            if buf.len() < pos + 8 {
                return Err(V2FormatError::InvalidTensorIndex(
                    "buffer too small for shape".to_string(),
                ));
            }
            let dim = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap_or([0; 8])) as usize;
            shape.push(dim);
            pos += 8;
        }

        // Offset
        if buf.len() < pos + 16 {
            return Err(V2FormatError::InvalidTensorIndex(
                "buffer too small for offset/size".to_string(),
            ));
        }
        let offset = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap_or([0; 8]));
        pos += 8;

        // Size
        let size = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap_or([0; 8]));
        pos += 8;

        Ok((
            Self {
                name,
                dtype,
                shape,
                offset,
                size,
            },
            pos,
        ))
    }
}

/// Tensor data type for APR v2 format.
///
/// # GGML Standard Compliance (GH-438)
///
/// CRITICAL: IDs in the 0–31 range MUST match the GGML standard (llama.cpp ggml.h).
/// realizar's `GgmlQuantType::from_id()` decodes these bytes directly.
///
/// GGML standard reference (authoritative: ggml.h `enum ggml_type`):
///   F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9,
///   Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15,
///   IQ2_XXS=16, IQ2_XS=17, ..., BF16=30
///
/// APR-native quantization types (AprQ4, AprQ8) use IDs >= 128 to avoid
/// collision with the GGML ID space. These have different block formats
/// than any GGML type and must NOT share IDs with GGML types.
///
/// Legacy note: APR files written before GH-438 used IDs 8 (Q4) and 9 (Q8),
/// which collide with GGML Q8_0=8 and Q8_1=9. `from_u8()` accepts both
/// old and new IDs for backwards compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorDType {
    /// 32-bit float (GGML type 0)
    F32 = 0,
    /// 16-bit float (GGML type 1)
    F16 = 1,
    /// Brain float 16 (GGML type 30)
    BF16 = 30,
    /// 64-bit float (APR extension, not in GGML)
    F64 = 3,
    /// 32-bit signed integer (APR extension, not in GGML)
    I32 = 4,
    /// 64-bit signed integer (APR extension, not in GGML)
    I64 = 5,
    /// 8-bit signed integer (APR extension, not in GGML)
    I8 = 6,
    /// 8-bit unsigned integer (APR extension, not in GGML)
    U8 = 7,
    /// APR-native 4-bit symmetric block quantization (NOT GGML Q4_0/Q4_K).
    /// Format: per-32-block [scale: f16 (2B)] + [16 packed nibble bytes]
    /// ID 128: outside GGML range to prevent collision.
    /// Legacy: was ID 8 (collided with GGML Q8_0). See GH-438.
    AprQ4 = 128,
    /// APR-native 8-bit single-scale quantization (NOT GGML Q8_0/Q8_1).
    /// Format: [scale: f32 (4B)] + [i8 x N] (single whole-tensor scale)
    /// ID 129: outside GGML range to prevent collision.
    /// Legacy: was ID 9 (collided with GGML Q8_1). See GH-438.
    AprQ8 = 129,
    /// GGUF Q4_K format (GGML type 12, raw super-blocks, ~4.5 bits/weight)
    /// Format: 256-element blocks with super-block scales
    Q4K = 12,
    /// GGUF Q6_K format (GGML type 14, raw super-blocks, ~6.5 bits/weight)
    Q6K = 14,
}

impl std::fmt::Display for TensorDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F64 => "F64",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::AprQ4 => "APR_Q4",
            Self::AprQ8 => "APR_Q8",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        };
        f.write_str(name)
    }
}

// ============================================================================
// Compile-time assertions: GGML-aligned IDs must match the standard (GH-438)
// ============================================================================
const _: () = assert!(TensorDType::F32 as u8 == 0, "F32 must be GGML type 0");
const _: () = assert!(TensorDType::F16 as u8 == 1, "F16 must be GGML type 1");
const _: () = assert!(TensorDType::BF16 as u8 == 30, "BF16 must be GGML type 30");
const _: () = assert!(
    TensorDType::Q4K as u8 == 12,
    "Q4K must be GGML type 12 (Q4_K)"
);
const _: () = assert!(
    TensorDType::Q6K as u8 == 14,
    "Q6K must be GGML type 14 (Q6_K)"
);
// APR-native types must be outside GGML range (>=128)
const _: () = assert!(
    TensorDType::AprQ4 as u8 >= 128,
    "AprQ4 must be outside GGML range"
);
const _: () = assert!(
    TensorDType::AprQ8 as u8 >= 128,
    "AprQ8 must be outside GGML range"
);

impl TensorDType {
    /// Convert from u8.
    ///
    /// Accepts both current IDs (128=AprQ4, 129=AprQ8) and legacy IDs
    /// (8=AprQ4, 9=AprQ8) for backwards compatibility with pre-GH-438 APR files.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            30 => Some(Self::BF16),
            3 => Some(Self::F64),
            4 => Some(Self::I32),
            5 => Some(Self::I64),
            6 => Some(Self::I8),
            7 => Some(Self::U8),
            // GH-438: Legacy IDs 8/9 (collided with GGML Q8_0/Q8_1)
            8 | 128 => Some(Self::AprQ4),
            9 | 129 => Some(Self::AprQ8),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }

    /// Get bytes per element (0 for packed types)
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::U8 | Self::AprQ8 => 1,
            Self::AprQ4 | Self::Q4K | Self::Q6K => 0, // Packed/block formats, need special handling
        }
    }

    /// Get type name
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::AprQ4 => "q4",
            Self::AprQ8 => "q8",
            Self::Q4K => "q4_k",
            Self::Q6K => "q6_k",
        }
    }
}

// ============================================================================
// Alignment Utilities
// ============================================================================

/// Align value up to the nearest multiple of alignment
#[must_use]
pub const fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

/// Align value up to 64-byte boundary
#[must_use]
pub const fn align_64(value: usize) -> usize {
    align_up(value, ALIGNMENT)
}

/// Calculate padding needed to reach alignment
#[must_use]
pub const fn padding_to_align(value: usize, alignment: usize) -> usize {
    let aligned = align_up(value, alignment);
    aligned - value
}

/// Check if value is 64-byte aligned
#[must_use]
pub const fn is_aligned_64(value: usize) -> bool {
    value.is_multiple_of(ALIGNMENT)
}

// The `AprV2Writer` / `AprV2StreamingWriter` / `AprV2Reader` / `AprV2ReaderRef`
// struct declarations now live alongside their `impl` blocks (in `writer.rs` and
// `streaming_writer.rs`) so private-field access stays module-local after the
// include!()→mod split (issue #2231).

#[cfg(test)]
mod bytes_in_tests {
    use super::{TensorDType, TensorIndexEntry};

    /// The range check both readers spelled out before it moved to `bytes_in`.
    fn reference(file: &[u8], data_offset: u64, offset: u64, size: u64) -> Option<&[u8]> {
        let abs_offset = data_offset.checked_add(offset)?;
        let start = usize::try_from(abs_offset).ok()?;
        let end = start.checked_add(usize::try_from(size).ok()?)?;
        file.get(start..end)
    }

    #[test]
    fn bytes_in_matches_the_readers_range_check() {
        let file: Vec<u8> = (0..32).collect();
        let edges = [0, 1, 7, 31, 32, 33, u64::MAX / 2, u64::MAX - 1, u64::MAX];
        for data_offset in edges {
            for offset in edges {
                for size in edges {
                    let entry = TensorIndexEntry::new("t", TensorDType::F32, vec![1], offset, size);
                    assert_eq!(
                        entry.bytes_in(&file, data_offset),
                        reference(&file, data_offset, offset, size),
                        "data_offset {data_offset} offset {offset} size {size}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod check_size_tests {
    use super::{TensorDType, TensorIndexEntry};
    use crate::v2::{AprV2Metadata, AprV2ReaderRef, AprV2Writer};

    #[test]
    fn a_shape_the_stored_bytes_cannot_hold_is_refused() {
        let fits = |dtype, shape: &[usize], size| {
            TensorIndexEntry::new("t", dtype, shape.to_vec(), 0, size).check_size()
        };
        for (dtype, shape, size) in [
            (TensorDType::F32, &[300, 256][..], 307_200),
            (TensorDType::F32, &[], 4),
            (TensorDType::F32, &[0, 8], 0),
            (TensorDType::BF16, &[3], 6),
            (TensorDType::I64, &[3], 24),
            (TensorDType::U8, &[3], 3),
            (TensorDType::AprQ8, &[10], 14),
            (TensorDType::AprQ8, &[0], 0),
            (TensorDType::AprQ4, &[33], 36),
            // 4 x 300 values: 5 blocks over the buffer, or 2 blocks in each of 4 rows.
            (TensorDType::Q4K, &[4, 300], 5 * 144),
            (TensorDType::Q4K, &[4, 300], 8 * 144),
            (TensorDType::Q6K, &[2, 256], 2 * 210),
            (TensorDType::Q6K, &[2, 2, 256], 4 * 210),
        ] {
            assert_eq!(fits(dtype, shape, size), Ok(()), "{dtype} {shape:?} {size}");
            for wrong in [size + 1, size + 144, size.wrapping_sub(1)] {
                assert!(
                    fits(dtype, shape, wrong).is_err(),
                    "{dtype} {shape:?} {wrong}"
                );
            }
        }
        let err = fits(TensorDType::F32, &[2_000_000, 256], 307_200).expect_err("too small");
        assert!(
            err.to_string().contains("tensor 't' has 307200 bytes"),
            "{err}"
        );
        assert!(
            fits(TensorDType::F32, &[usize::MAX, 2], 8).is_err(),
            "overflow"
        );
        assert!(
            fits(TensorDType::Q4K, &[usize::MAX, 1], 144).is_err(),
            "overflow"
        );
    }

    #[test]
    fn every_writer_method_stores_the_size_its_shape_needs() {
        let data: Vec<f32> = (0..2 * 300).map(|i| (i as f32 * 0.37).sin()).collect();
        let shape = || vec![2, 300];
        let mut writer = AprV2Writer::new(AprV2Metadata::new("test"));
        writer.add_f32_tensor("f32", shape(), &data);
        writer.add_f16_tensor("f16", shape(), &data);
        writer.add_q8_tensor("q8", shape(), &data);
        writer.add_q4_tensor("q4", shape(), &data);
        let bytes = writer.write().expect("write");
        let reader = AprV2ReaderRef::from_bytes(&bytes).expect("read");
        assert_eq!(reader.tensor_index().len(), 4);
        for entry in reader.tensor_index() {
            assert_eq!(entry.check_size(), Ok(()));
        }
    }
}
