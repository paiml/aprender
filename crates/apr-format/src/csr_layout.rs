//! Canonical `.apr` v2 tensor layout for CSR and masked CSR matrices
//! (BIO-APR-CSR-001, issue #8259, parent #7806; APR-BIO-NB-001 Phase 1 line 220).
//!
//! A matrix is stored as fixed-name tensors inside the existing v2 container
//! ([`crate::v2::AprV2Writer`] / [`crate::v2::AprV2Reader`]); no new container
//! format and no new dependencies.
//!
//! | Tensor                    | Contents                                              | Presence      |
//! |---------------------------|-------------------------------------------------------|---------------|
//! | `csr.shape`               | `[nrows, ncols]` as two little-endian `u64`           | always        |
//! | `csr.offsets`             | `nrows + 1` little-endian `u64`, `offsets[0] == 0`     | always        |
//! | `csr.col_indices`         | `nnz` indices, `u32` or `u64` (see metadata tag)     | always        |
//! | `csr.values`              | `nnz` values, `u32`, `u8` or `f32` (see metadata tag)| always        |
//! | `mask.offsets`            | `nrows + 1` little-endian `u64`                       | only if masked|
//! | `mask.col_indices`        | index width per metadata tag                          | only if masked|
//! | `col.{field}.offsets`     | `ncols + 1` little-endian `u64` byte offsets          | per field    |
//! | `col.{field}.bytes`       | concatenated UTF-8 payload of that field             | per field    |
//!
//! Every tensor is stored as raw bytes with dtype [`crate::v2::TensorDType::U8`].
//! The element width and kind of the index and value tensors are recorded in one
//! metadata key, [`METADATA_CSR_LAYOUT`] (`"index=u32;value=u8;mask_index=u64"`).
//! That key is a single string on purpose: `AprV2Metadata::custom` is a `HashMap`,
//! so several keys would serialize in an unstable order.

use std::collections::{BTreeMap, BTreeSet};

use crate::v2::{AprV2Metadata, AprV2Reader, AprV2Writer, TensorDType};

/// Shape tensor: `[nrows, ncols]` as two little-endian `u64`.
pub const TENSOR_CSR_SHAPE: &str = "csr.shape";
/// Row offsets: `nrows + 1` little-endian `u64`.
pub const TENSOR_CSR_OFFSETS: &str = "csr.offsets";
/// Column indices of the observed entries.
pub const TENSOR_CSR_COL_INDICES: &str = "csr.col_indices";
/// Observed values, one per column index.
pub const TENSOR_CSR_VALUES: &str = "csr.values";
/// Mask row offsets (present only together with [`TENSOR_MASK_COL_INDICES`]).
pub const TENSOR_MASK_OFFSETS: &str = "mask.offsets";
/// Mask column indices (present only together with [`TENSOR_MASK_OFFSETS`]).
pub const TENSOR_MASK_COL_INDICES: &str = "mask.col_indices";
/// Metadata key that records the index and value widths of the container.
pub const METADATA_CSR_LAYOUT: &str = "csr_layout";

const MODEL_TYPE: &str = "csr_matrix";
const COL_PREFIX: &str = "col.";

/// Column indices of a CSR matrix, in either width.
#[derive(Debug, Clone, PartialEq)]
pub enum CsrIndexVec {
    /// 32-bit column indices.
    U32(Vec<u32>),
    /// 64-bit column indices.
    U64(Vec<u64>),
}

/// Values of a CSR matrix, one per observed entry.
#[derive(Debug, Clone, PartialEq)]
pub enum CsrValueVec {
    /// 32-bit unsigned counts (for example k-mer counts).
    U32(Vec<u32>),
    /// 8-bit unsigned values (for example variant dosage `0..=2`).
    U8(Vec<u8>),
    /// 32-bit float weights.
    F32(Vec<f32>),
}

/// Mask of positions that are structurally present but not observed.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMask {
    /// Row offsets of the mask, `nrows + 1` entries, `offsets[0] == 0`.
    pub offsets: Vec<u64>,
    /// Masked column indices, strictly increasing within each row.
    pub col_indices: CsrIndexVec,
}

/// A CSR matrix with optional mask and optional per-column string table.
#[derive(Debug, Clone, PartialEq)]
pub struct AprCsrMatrix {
    /// Number of rows (kept as `u64` so empty shapes survive a round-trip).
    pub nrows: u64,
    /// Number of columns.
    pub ncols: u64,
    /// Row offsets of the observed entries, `nrows + 1` entries.
    pub offsets: Vec<u64>,
    /// Column indices of the observed entries.
    pub col_indices: CsrIndexVec,
    /// Observed values, one per column index.
    pub values: CsrValueVec,
    /// Optional mask; `None` means the `mask.*` tensors are absent.
    pub mask: Option<CsrMask>,
    /// Optional per-column string fields, each with exactly `ncols` entries.
    pub col_table: BTreeMap<String, Vec<String>>,
}

/// Errors from building, validating, or reading a CSR `.apr` layout.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CsrLayoutError {
    /// Offsets violate the CSR invariants (`[0] == 0`, monotonic, last == data length).
    #[error("invalid offsets: {0}")]
    InvalidOffsets(String),
    /// Column indices within a row are not strictly increasing.
    #[error("row {row}: column indices are not strictly increasing")]
    UnsortedOrDuplicateColumn {
        /// Row in which the violation occurred.
        row: usize,
    },
    /// A column index is `>= ncols`.
    #[error("row {row}: column index {col} is out of bounds for ncols {ncols}")]
    ColumnOutOfBounds {
        /// Row in which the violation occurred.
        row: usize,
        /// Offending column index.
        col: u64,
        /// Declared column count.
        ncols: u64,
    },
    /// Two parallel sequences have different lengths.
    #[error("length mismatch for {what}: expected {expected}, found {actual}")]
    LengthMismatch {
        /// Name of the sequence that is the wrong length.
        what: &'static str,
        /// Length the layout requires.
        expected: usize,
        /// Length that was found.
        actual: usize,
    },
    /// A masked column is also an observed column in the same row.
    #[error("row {row}: mask column {col} overlaps an observed value")]
    MaskOverlapWithValue {
        /// Row in which the overlap occurred.
        row: usize,
        /// Column that is both masked and observed.
        col: u64,
    },
    /// Exactly one of `mask.offsets` / `mask.col_indices` is present.
    #[error("partial mask: {present} is present but {missing} is missing")]
    PartialMaskTensors {
        /// Mask tensor that is present.
        present: &'static str,
        /// Mask tensor that is missing.
        missing: &'static str,
    },
    /// A column-table field does not have `ncols` entries.
    #[error("column field {field:?}: expected {expected} entries, found {actual}")]
    ColumnTableLengthMismatch {
        /// Field name.
        field: String,
        /// Number of entries the layout requires (`ncols`).
        expected: usize,
        /// Number of entries found.
        actual: usize,
    },
    /// A column-table field name is empty or contains characters outside `[a-z0-9_]`.
    #[error("invalid column field name {0:?}: must be non-empty and match [a-z0-9_]+")]
    InvalidColumnFieldName(String),
    /// A column-table payload is not valid UTF-8.
    #[error("column field {field:?} is not valid UTF-8")]
    InvalidUtf8 {
        /// Field name whose payload is invalid.
        field: String,
    },
    /// A required tensor is absent from the container.
    #[error("missing tensor {0:?}")]
    MissingTensor(String),
    /// A tensor's byte length does not match its element type or the expected count.
    #[error("tensor {tensor:?}: expected {expected} bytes, found {actual}")]
    UnexpectedByteLength {
        /// Tensor name.
        tensor: String,
        /// Byte length the layout requires.
        expected: usize,
        /// Byte length that was found.
        actual: usize,
    },
    /// Container-level failure: bad checksum, truncation, or a malformed layout tag.
    #[error("format error: {0}")]
    FormatError(String),
}

// ============================================================================
// Element widths and helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Width {
    U32,
    U64,
}

impl Width {
    fn name(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValueKind {
    U32,
    U8,
    F32,
}

impl ValueKind {
    fn name(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::U8 => "u8",
            Self::F32 => "f32",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "u32" => Some(Self::U32),
            "u8" => Some(Self::U8),
            "f32" => Some(Self::F32),
            _ => None,
        }
    }
}

struct LayoutTag {
    index: Width,
    value: ValueKind,
    mask_index: Option<Width>,
}

fn fmt_err(e: impl std::fmt::Display) -> CsrLayoutError {
    CsrLayoutError::FormatError(e.to_string())
}

fn bad_layout(raw: &str) -> CsrLayoutError {
    CsrLayoutError::FormatError(format!("invalid {METADATA_CSR_LAYOUT} tag {raw:?}"))
}

fn to_usize(v: u64, what: &str) -> Result<usize, CsrLayoutError> {
    usize::try_from(v)
        .map_err(|_| CsrLayoutError::FormatError(format!("{what} = {v} exceeds usize")))
}

fn valid_field_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl CsrIndexVec {
    fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    fn get(&self, k: usize) -> Option<u64> {
        match self {
            Self::U32(v) => v.get(k).map(|&c| u64::from(c)),
            Self::U64(v) => v.get(k).copied(),
        }
    }

    fn width(&self) -> Width {
        match self {
            Self::U32(_) => Width::U32,
            Self::U64(_) => Width::U64,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::U32(v) => v.iter().flat_map(|c| c.to_le_bytes()).collect(),
            Self::U64(v) => v.iter().flat_map(|c| c.to_le_bytes()).collect(),
        }
    }
}

impl CsrValueVec {
    fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    fn kind(&self) -> ValueKind {
        match self {
            Self::U32(_) => ValueKind::U32,
            Self::U8(_) => ValueKind::U8,
            Self::F32(_) => ValueKind::F32,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::U32(v) => v.iter().flat_map(|c| c.to_le_bytes()).collect(),
            Self::U8(v) => v.clone(),
            Self::F32(v) => v.iter().flat_map(|c| c.to_le_bytes()).collect(),
        }
    }
}

/// Checks the CSR offset invariants for `nrows` rows over `data_len` entries.
fn check_offsets(
    offsets: &[u64],
    nrows: usize,
    data_len: usize,
    what: &'static str,
) -> Result<(), CsrLayoutError> {
    let expected = nrows
        .checked_add(1)
        .ok_or_else(|| CsrLayoutError::FormatError(format!("{what}: nrows + 1 overflows")))?;
    if offsets.len() != expected {
        return Err(CsrLayoutError::LengthMismatch {
            what,
            expected,
            actual: offsets.len(),
        });
    }
    if offsets.first() != Some(&0) {
        return Err(CsrLayoutError::InvalidOffsets(format!(
            "{what}[0] must be 0"
        )));
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(CsrLayoutError::InvalidOffsets(format!(
            "{what} is not monotonic non-decreasing"
        )));
    }
    if offsets.last().copied() != Some(data_len as u64) {
        return Err(CsrLayoutError::InvalidOffsets(format!(
            "{what}[nrows] must equal the data length {data_len}"
        )));
    }
    Ok(())
}

/// Returns the column indices of one row, after the offsets have been checked.
fn row_cols(idx: &CsrIndexVec, offsets: &[u64], row: usize) -> Result<Vec<u64>, CsrLayoutError> {
    let (start, end) = offsets
        .get(row)
        .zip(offsets.get(row + 1))
        .ok_or_else(|| CsrLayoutError::InvalidOffsets(format!("row {row} is outside offsets")))?;
    let (start, end) = (to_usize(*start, "offset")?, to_usize(*end, "offset")?);
    (start..end)
        .map(|k| {
            idx.get(k).ok_or_else(|| {
                CsrLayoutError::InvalidOffsets(format!("offset {end} exceeds the index length"))
            })
        })
        .collect()
}

/// Checks that one row's columns are strictly increasing and below `ncols`.
fn check_row_sorted(cols: &[u64], row: usize, ncols: u64) -> Result<(), CsrLayoutError> {
    let mut prev: Option<u64> = None;
    for &col in cols {
        if col >= ncols {
            return Err(CsrLayoutError::ColumnOutOfBounds { row, col, ncols });
        }
        if prev.is_some_and(|p| p >= col) {
            return Err(CsrLayoutError::UnsortedOrDuplicateColumn { row });
        }
        prev = Some(col);
    }
    Ok(())
}

fn u64_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn shape_bytes(nrows: u64, ncols: u64) -> Vec<u8> {
    let mut out = nrows.to_le_bytes().to_vec();
    out.extend_from_slice(&ncols.to_le_bytes());
    out
}

fn push_raw(writer: &mut AprV2Writer, name: &str, data: Vec<u8>) {
    writer.add_tensor(name.to_string(), TensorDType::U8, vec![data.len()], data);
}

fn push_col_table(writer: &mut AprV2Writer, table: &BTreeMap<String, Vec<String>>) {
    for (field, values) in table {
        let mut offsets = Vec::with_capacity(values.len() + 1);
        let mut bytes = Vec::new();
        offsets.push(0u64);
        for value in values {
            bytes.extend_from_slice(value.as_bytes());
            offsets.push(bytes.len() as u64);
        }
        push_raw(
            writer,
            &format!("{COL_PREFIX}{field}.offsets"),
            u64_bytes(&offsets),
        );
        push_raw(writer, &format!("{COL_PREFIX}{field}.bytes"), bytes);
    }
}

// ============================================================================
// Writing
// ============================================================================

impl AprCsrMatrix {
    /// Checks every CSR invariant: offsets, per-row column order and bounds,
    /// mask shape and row-wise disjointness, and column-table field names and lengths.
    ///
    /// # Errors
    /// Returns the first violated invariant as a [`CsrLayoutError`].
    pub fn validate(&self) -> Result<(), CsrLayoutError> {
        let nrows = to_usize(self.nrows, "nrows")?;
        let ncols = to_usize(self.ncols, "ncols")?;
        check_offsets(&self.offsets, nrows, self.col_indices.len(), "csr.offsets")?;
        if self.values.len() != self.col_indices.len() {
            return Err(CsrLayoutError::LengthMismatch {
                what: TENSOR_CSR_VALUES,
                expected: self.col_indices.len(),
                actual: self.values.len(),
            });
        }
        for row in 0..nrows {
            let cols = row_cols(&self.col_indices, &self.offsets, row)?;
            check_row_sorted(&cols, row, self.ncols)?;
        }
        if let Some(mask) = &self.mask {
            self.validate_mask(mask, nrows)?;
        }
        self.validate_col_table(ncols)
    }

    fn validate_mask(&self, mask: &CsrMask, nrows: usize) -> Result<(), CsrLayoutError> {
        check_offsets(
            &mask.offsets,
            nrows,
            mask.col_indices.len(),
            TENSOR_MASK_OFFSETS,
        )?;
        for row in 0..nrows {
            let masked = row_cols(&mask.col_indices, &mask.offsets, row)?;
            check_row_sorted(&masked, row, self.ncols)?;
            let observed = row_cols(&self.col_indices, &self.offsets, row)?;
            if let Some(col) = masked
                .iter()
                .copied()
                .find(|c| observed.binary_search(c).is_ok())
            {
                return Err(CsrLayoutError::MaskOverlapWithValue { row, col });
            }
        }
        Ok(())
    }

    fn validate_col_table(&self, ncols: usize) -> Result<(), CsrLayoutError> {
        for (field, values) in &self.col_table {
            if !valid_field_name(field) {
                return Err(CsrLayoutError::InvalidColumnFieldName(field.clone()));
            }
            if values.len() != ncols {
                return Err(CsrLayoutError::ColumnTableLengthMismatch {
                    field: field.clone(),
                    expected: ncols,
                    actual: values.len(),
                });
            }
        }
        Ok(())
    }

    fn layout_tag(&self) -> String {
        let mut tag = format!(
            "index={};value={}",
            self.col_indices.width().name(),
            self.values.kind().name()
        );
        if let Some(mask) = &self.mask {
            tag.push_str(";mask_index=");
            tag.push_str(mask.col_indices.width().name());
        }
        tag
    }

    /// Validates the matrix and serializes it to deterministic `.apr` v2 bytes.
    ///
    /// # Errors
    /// Returns a [`CsrLayoutError`] if validation fails or the container cannot be written.
    pub fn to_apr_bytes(&self) -> Result<Vec<u8>, CsrLayoutError> {
        self.validate()?;
        let mut meta = AprV2Metadata::new(MODEL_TYPE);
        meta.custom.insert(
            METADATA_CSR_LAYOUT.to_string(),
            serde_json::Value::String(self.layout_tag()),
        );
        let mut writer = AprV2Writer::new(meta);
        push_raw(
            &mut writer,
            TENSOR_CSR_SHAPE,
            shape_bytes(self.nrows, self.ncols),
        );
        push_raw(&mut writer, TENSOR_CSR_OFFSETS, u64_bytes(&self.offsets));
        push_raw(
            &mut writer,
            TENSOR_CSR_COL_INDICES,
            self.col_indices.to_bytes(),
        );
        push_raw(&mut writer, TENSOR_CSR_VALUES, self.values.to_bytes());
        if let Some(mask) = &self.mask {
            push_raw(&mut writer, TENSOR_MASK_OFFSETS, u64_bytes(&mask.offsets));
            push_raw(
                &mut writer,
                TENSOR_MASK_COL_INDICES,
                mask.col_indices.to_bytes(),
            );
        }
        push_col_table(&mut writer, &self.col_table);
        writer.write().map_err(fmt_err)
    }

    /// Reads, decodes, and validates a CSR matrix from `.apr` v2 bytes.
    ///
    /// # Errors
    /// Returns a [`CsrLayoutError`] for a corrupt container, a missing or partial
    /// tensor, a byte length that does not match its element type, invalid UTF-8
    /// in the column table, or any violated CSR invariant.
    pub fn from_apr_bytes(bytes: &[u8]) -> Result<Self, CsrLayoutError> {
        let reader = AprV2Reader::from_bytes(bytes).map_err(fmt_err)?;
        let tag = parse_layout_tag(&reader)?;
        let (nrows, ncols) = read_shape(&reader)?;
        let matrix = AprCsrMatrix {
            nrows,
            ncols,
            offsets: read_u64s(&reader, TENSOR_CSR_OFFSETS)?,
            col_indices: read_indices(&reader, TENSOR_CSR_COL_INDICES, tag.index)?,
            values: read_values(&reader, TENSOR_CSR_VALUES, tag.value)?,
            mask: read_mask(&reader, tag.mask_index)?,
            col_table: read_col_table(&reader)?,
        };
        matrix.validate()?;
        Ok(matrix)
    }
}

// ============================================================================
// Reading
// ============================================================================

fn parse_layout_tag(reader: &AprV2Reader) -> Result<LayoutTag, CsrLayoutError> {
    let raw = reader
        .metadata()
        .custom
        .get(METADATA_CSR_LAYOUT)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            CsrLayoutError::FormatError(format!("missing {METADATA_CSR_LAYOUT} metadata"))
        })?;
    let (mut index, mut value, mut mask_index) = (None, None, None);
    for part in raw.split(';') {
        let (key, val) = part.split_once('=').ok_or_else(|| bad_layout(raw))?;
        match key {
            "index" => index = Width::parse(val),
            "value" => value = ValueKind::parse(val),
            "mask_index" => mask_index = Width::parse(val),
            _ => return Err(bad_layout(raw)),
        }
    }
    Ok(LayoutTag {
        index: index.ok_or_else(|| bad_layout(raw))?,
        value: value.ok_or_else(|| bad_layout(raw))?,
        mask_index,
    })
}

fn tensor<'a>(reader: &'a AprV2Reader, name: &str) -> Result<&'a [u8], CsrLayoutError> {
    if reader.get_tensor(name).is_none() {
        return Err(CsrLayoutError::MissingTensor(name.to_string()));
    }
    reader.get_tensor_data(name).ok_or_else(|| {
        CsrLayoutError::FormatError(format!("tensor {name:?} lies outside the file"))
    })
}

fn expect_len(name: &str, raw: &[u8], expected: usize) -> Result<(), CsrLayoutError> {
    if raw.len() == expected {
        Ok(())
    } else {
        Err(CsrLayoutError::UnexpectedByteLength {
            tensor: name.to_string(),
            expected,
            actual: raw.len(),
        })
    }
}

/// Requires `raw` to be a whole number of `unit`-byte elements.
fn expect_multiple(name: &str, raw: &[u8], unit: usize) -> Result<(), CsrLayoutError> {
    if raw.len().is_multiple_of(unit) {
        Ok(())
    } else {
        Err(CsrLayoutError::UnexpectedByteLength {
            tensor: name.to_string(),
            expected: raw.len().div_ceil(unit) * unit,
            actual: raw.len(),
        })
    }
}

fn read_shape(reader: &AprV2Reader) -> Result<(u64, u64), CsrLayoutError> {
    let raw = tensor(reader, TENSOR_CSR_SHAPE)?;
    expect_len(TENSOR_CSR_SHAPE, raw, 16)?;
    let le = |b: &[u8]| -> Option<u64> { Some(u64::from_le_bytes(b.try_into().ok()?)) };
    let nrows = raw.get(..8).and_then(le);
    let ncols = raw.get(8..16).and_then(le);
    match (nrows, ncols) {
        (Some(r), Some(c)) => Ok((r, c)),
        _ => Err(fmt_err("csr.shape is not two u64 values")),
    }
}

fn read_u64s(reader: &AprV2Reader, name: &str) -> Result<Vec<u64>, CsrLayoutError> {
    let raw = tensor(reader, name)?;
    expect_multiple(name, raw, 8)?;
    Ok(raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect())
}

fn read_indices(
    reader: &AprV2Reader,
    name: &str,
    width: Width,
) -> Result<CsrIndexVec, CsrLayoutError> {
    let raw = tensor(reader, name)?;
    match width {
        Width::U32 => {
            expect_multiple(name, raw, 4)?;
            Ok(CsrIndexVec::U32(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect(),
            ))
        }
        Width::U64 => Ok(CsrIndexVec::U64(read_u64s(reader, name)?)),
    }
}

fn read_values(
    reader: &AprV2Reader,
    name: &str,
    kind: ValueKind,
) -> Result<CsrValueVec, CsrLayoutError> {
    let raw = tensor(reader, name)?;
    match kind {
        ValueKind::U8 => Ok(CsrValueVec::U8(raw.to_vec())),
        ValueKind::U32 => {
            expect_multiple(name, raw, 4)?;
            Ok(CsrValueVec::U32(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect(),
            ))
        }
        ValueKind::F32 => {
            expect_multiple(name, raw, 4)?;
            Ok(CsrValueVec::F32(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            ))
        }
    }
}

fn read_mask(
    reader: &AprV2Reader,
    mask_index: Option<Width>,
) -> Result<Option<CsrMask>, CsrLayoutError> {
    let has_offsets = reader.get_tensor(TENSOR_MASK_OFFSETS).is_some();
    let has_indices = reader.get_tensor(TENSOR_MASK_COL_INDICES).is_some();
    match (has_offsets, has_indices) {
        (false, false) => match mask_index {
            None => Ok(None),
            Some(_) => Err(CsrLayoutError::MissingTensor(
                TENSOR_MASK_OFFSETS.to_string(),
            )),
        },
        (true, false) => Err(CsrLayoutError::PartialMaskTensors {
            present: TENSOR_MASK_OFFSETS,
            missing: TENSOR_MASK_COL_INDICES,
        }),
        (false, true) => Err(CsrLayoutError::PartialMaskTensors {
            present: TENSOR_MASK_COL_INDICES,
            missing: TENSOR_MASK_OFFSETS,
        }),
        (true, true) => {
            let width = mask_index.ok_or_else(|| {
                CsrLayoutError::FormatError(format!(
                    "mask tensors present but {METADATA_CSR_LAYOUT} declares no mask_index"
                ))
            })?;
            Ok(Some(CsrMask {
                offsets: read_u64s(reader, TENSOR_MASK_OFFSETS)?,
                col_indices: read_indices(reader, TENSOR_MASK_COL_INDICES, width)?,
            }))
        }
    }
}

fn read_col_table(reader: &AprV2Reader) -> Result<BTreeMap<String, Vec<String>>, CsrLayoutError> {
    let mut fields = BTreeSet::new();
    for name in reader.tensor_names() {
        let Some(rest) = name.strip_prefix(COL_PREFIX) else {
            continue;
        };
        let field = rest
            .strip_suffix(".offsets")
            .or_else(|| rest.strip_suffix(".bytes"))
            .ok_or_else(|| CsrLayoutError::FormatError(format!("unexpected tensor {name:?}")))?;
        fields.insert(field.to_string());
    }
    let mut table = BTreeMap::new();
    for field in fields {
        if !valid_field_name(&field) {
            return Err(CsrLayoutError::InvalidColumnFieldName(field));
        }
        let offsets = read_u64s(reader, &format!("{COL_PREFIX}{field}.offsets"))?;
        let bytes = tensor(reader, &format!("{COL_PREFIX}{field}.bytes"))?;
        let values = decode_strings(&field, &offsets, bytes)?;
        table.insert(field, values);
    }
    Ok(table)
}

fn decode_strings(
    field: &str,
    offsets: &[u64],
    bytes: &[u8],
) -> Result<Vec<String>, CsrLayoutError> {
    if offsets.first() != Some(&0) {
        return Err(CsrLayoutError::InvalidOffsets(format!(
            "column field {field:?} offsets must start at 0"
        )));
    }
    if offsets.last().copied() != Some(bytes.len() as u64) {
        return Err(CsrLayoutError::InvalidOffsets(format!(
            "column field {field:?} offsets must end at the payload length {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(offsets.len().saturating_sub(1));
    for pair in offsets.windows(2) {
        let (start, end) = (to_usize(pair[0], "offset")?, to_usize(pair[1], "offset")?);
        if end < start {
            return Err(CsrLayoutError::InvalidOffsets(format!(
                "column field {field:?} offsets are not monotonic"
            )));
        }
        let slice = bytes.get(start..end).ok_or_else(|| {
            CsrLayoutError::InvalidOffsets(format!("column field {field:?} offset past payload"))
        })?;
        let text = std::str::from_utf8(slice).map_err(|_| CsrLayoutError::InvalidUtf8 {
            field: field.to_string(),
        })?;
        out.push(text.to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kmer_counts() -> AprCsrMatrix {
        AprCsrMatrix {
            nrows: 2,
            ncols: 4,
            offsets: vec![0, 2, 3],
            col_indices: CsrIndexVec::U32(vec![0, 3, 2]),
            values: CsrValueVec::U32(vec![5, 1, 7]),
            mask: None,
            col_table: BTreeMap::new(),
        }
    }

    fn expression_f32() -> AprCsrMatrix {
        AprCsrMatrix {
            nrows: 2,
            ncols: 3,
            offsets: vec![0, 1, 3],
            col_indices: CsrIndexVec::U32(vec![2, 0, 1]),
            values: CsrValueVec::F32(vec![0.5, -1.25, 3.0]),
            mask: None,
            col_table: BTreeMap::new(),
        }
    }

    fn masked_dosage() -> AprCsrMatrix {
        let mut col_table = BTreeMap::new();
        col_table.insert(
            "sample_id".to_string(),
            vec!["s1".to_string(), "s2".to_string(), "s3".to_string()],
        );
        col_table.insert(
            "label_1".to_string(),
            vec!["naïve".to_string(), String::new(), "β".to_string()],
        );
        AprCsrMatrix {
            nrows: 2,
            ncols: 3,
            offsets: vec![0, 2, 3],
            col_indices: CsrIndexVec::U64(vec![0, 2, 1]),
            values: CsrValueVec::U8(vec![0, 2, 1]),
            mask: Some(CsrMask {
                offsets: vec![0, 1, 3],
                col_indices: CsrIndexVec::U64(vec![1, 0, 2]),
            }),
            col_table,
        }
    }

    fn u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u64s(v: &[u64]) -> Vec<u8> {
        u64_bytes(v)
    }

    /// Builds a raw container with the given layout tag and tensors, so tests can
    /// place corrupt or partial tensors that the writer would refuse to produce.
    fn raw_apr(layout: Option<&str>, tensors: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut meta = AprV2Metadata::new(MODEL_TYPE);
        if let Some(tag) = layout {
            meta.custom.insert(
                METADATA_CSR_LAYOUT.to_string(),
                serde_json::Value::String(tag.to_string()),
            );
        }
        let mut writer = AprV2Writer::new(meta);
        for (name, data) in tensors {
            push_raw(&mut writer, name, data.clone());
        }
        writer.write().expect("raw container write")
    }

    /// A valid unmasked u32-index, u32-value file: 2x4 k-mer counts.
    fn kmer_tensors() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            (TENSOR_CSR_SHAPE, shape_bytes(2, 4)),
            (TENSOR_CSR_OFFSETS, u64s(&[0, 2, 3])),
            (TENSOR_CSR_COL_INDICES, u32s(&[0, 3, 2])),
            (TENSOR_CSR_VALUES, u32s(&[5, 1, 7])),
        ]
    }

    const KMER_LAYOUT: &str = "index=u32;value=u32";

    /// Replaces the payload of one named tensor.
    fn with(
        mut tensors: Vec<(&'static str, Vec<u8>)>,
        name: &str,
        data: Vec<u8>,
    ) -> Vec<(&'static str, Vec<u8>)> {
        for (n, d) in &mut tensors {
            if *n == name {
                *d = data.clone();
            }
        }
        tensors
    }

    fn as_refs(tensors: &[(&'static str, Vec<u8>)]) -> Vec<(&'static str, Vec<u8>)> {
        tensors.to_vec()
    }

    fn roundtrip(m: &AprCsrMatrix) -> AprCsrMatrix {
        let bytes = m.to_apr_bytes().expect("to_apr_bytes");
        AprCsrMatrix::from_apr_bytes(&bytes).expect("from_apr_bytes")
    }

    fn tensor_names(bytes: &[u8]) -> Vec<String> {
        let r = AprV2Reader::from_bytes(bytes).expect("reader");
        r.tensor_names().iter().map(|s| (*s).to_string()).collect()
    }

    // ---- round-trips -------------------------------------------------------

    #[test]
    fn empty_0x0_roundtrip_preserves_shape() {
        let m = AprCsrMatrix {
            nrows: 0,
            ncols: 0,
            offsets: vec![0],
            col_indices: CsrIndexVec::U32(vec![]),
            values: CsrValueVec::U8(vec![]),
            mask: None,
            col_table: BTreeMap::new(),
        };
        let back = roundtrip(&m);
        assert_eq!((back.nrows, back.ncols), (0, 0));
        assert_eq!(back, m);
    }

    #[test]
    fn empty_0x5_and_3x0_roundtrip_preserve_shape() {
        let zero_rows = AprCsrMatrix {
            nrows: 0,
            ncols: 5,
            offsets: vec![0],
            col_indices: CsrIndexVec::U64(vec![]),
            values: CsrValueVec::F32(vec![]),
            mask: None,
            col_table: BTreeMap::new(),
        };
        let back = roundtrip(&zero_rows);
        assert_eq!((back.nrows, back.ncols), (0, 5));

        let zero_cols = AprCsrMatrix {
            nrows: 3,
            ncols: 0,
            offsets: vec![0, 0, 0, 0],
            col_indices: CsrIndexVec::U32(vec![]),
            values: CsrValueVec::U32(vec![]),
            mask: None,
            col_table: BTreeMap::new(),
        };
        let back = roundtrip(&zero_cols);
        assert_eq!((back.nrows, back.ncols), (3, 0));
        assert_eq!(back, zero_cols);
    }

    #[test]
    fn unmasked_u32_counts_roundtrip_and_mask_tensors_absent() {
        let m = kmer_counts();
        assert_eq!(roundtrip(&m), m);
        let names = tensor_names(&m.to_apr_bytes().expect("bytes"));
        assert!(names.iter().any(|n| n == TENSOR_CSR_SHAPE));
        assert!(names.iter().all(|n| !n.starts_with("mask.")));
        assert!(names.iter().all(|n| !n.starts_with("col.")));
    }

    #[test]
    fn unmasked_f32_values_roundtrip() {
        let m = expression_f32();
        assert_eq!(roundtrip(&m), m);
        let names = tensor_names(&m.to_apr_bytes().expect("bytes"));
        assert!(names.iter().all(|n| !n.starts_with("mask.")));
    }

    #[test]
    fn masked_u8_u64_with_col_table_roundtrip() {
        let m = masked_dosage();
        let back = roundtrip(&m);
        assert_eq!(back, m);
        assert_eq!(back.col_table["label_1"][0], "naïve");
        let names = tensor_names(&m.to_apr_bytes().expect("bytes"));
        assert!(names.iter().any(|n| n == TENSOR_MASK_OFFSETS));
        assert!(names.iter().any(|n| n == TENSOR_MASK_COL_INDICES));
    }

    #[test]
    fn serialization_is_bit_identical_across_calls() {
        for m in [kmer_counts(), expression_f32(), masked_dosage()] {
            let first = m.to_apr_bytes().expect("first");
            let second = m.to_apr_bytes().expect("second");
            assert_eq!(first, second);
        }
    }

    #[test]
    fn error_is_std_error_and_displays_detail() {
        fn assert_error<E: std::error::Error + Send + Sync + 'static>(_: &E) {}
        assert_error(&CsrLayoutError::MissingTensor("x".into()));
        assert!(CsrLayoutError::FormatError("boom".into())
            .to_string()
            .contains("boom"));
    }

    // ---- write-side refusals (one per variant) -----------------------------

    #[test]
    fn refuses_nonzero_offset_zero() {
        let mut m = kmer_counts();
        m.offsets[0] = 1;
        assert!(matches!(
            m.to_apr_bytes(),
            Err(CsrLayoutError::InvalidOffsets(_))
        ));
    }

    #[test]
    fn refuses_non_monotonic_offsets() {
        let mut m = kmer_counts();
        m.offsets = vec![0, 3, 2];
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::InvalidOffsets(_))
        ));
    }

    #[test]
    fn refuses_offsets_len_not_nrows_plus_one() {
        let mut m = kmer_counts();
        m.offsets = vec![0, 3];
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::LengthMismatch {
                what: "csr.offsets",
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn refuses_col_and_value_length_mismatch() {
        let mut m = kmer_counts();
        m.values = CsrValueVec::U32(vec![5, 1]);
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::LengthMismatch {
                what: TENSOR_CSR_VALUES,
                ..
            })
        ));
    }

    #[test]
    fn refuses_unsorted_column_in_row() {
        let mut m = kmer_counts();
        m.col_indices = CsrIndexVec::U32(vec![3, 0, 2]);
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::UnsortedOrDuplicateColumn { row: 0 })
        ));
    }

    #[test]
    fn refuses_duplicate_column_in_row() {
        let mut m = kmer_counts();
        m.col_indices = CsrIndexVec::U32(vec![1, 1, 2]);
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::UnsortedOrDuplicateColumn { row: 0 })
        ));
    }

    #[test]
    fn refuses_column_at_or_beyond_ncols() {
        let mut m = kmer_counts();
        m.col_indices = CsrIndexVec::U32(vec![0, 3, 4]);
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::ColumnOutOfBounds {
                row: 1,
                col: 4,
                ncols: 4
            })
        ));
    }

    #[test]
    fn refuses_mask_overlapping_observed_value() {
        let mut m = masked_dosage();
        // Row 0 observes column 0 and 2; masking column 2 overlaps.
        m.mask = Some(CsrMask {
            offsets: vec![0, 1, 3],
            col_indices: CsrIndexVec::U64(vec![2, 0, 2]),
        });
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::MaskOverlapWithValue { row: 0, col: 2 })
        ));
    }

    #[test]
    fn refuses_mask_offsets_wrong_length() {
        let mut m = masked_dosage();
        if let Some(mask) = &mut m.mask {
            mask.offsets = vec![0, 3];
        }
        assert!(matches!(
            m.validate(),
            Err(CsrLayoutError::LengthMismatch {
                what: TENSOR_MASK_OFFSETS,
                ..
            })
        ));
    }

    #[test]
    fn refuses_col_table_wrong_length() {
        let mut m = masked_dosage();
        m.col_table
            .insert("short".to_string(), vec!["only_one".to_string()]);
        assert!(matches!(
            m.to_apr_bytes(),
            Err(CsrLayoutError::ColumnTableLengthMismatch {
                expected: 3,
                actual: 1,
                ..
            })
        ));
    }

    #[test]
    fn refuses_invalid_column_field_names() {
        for bad in ["", "Bad", "x-y", "a.b", "sp ace"] {
            let mut m = masked_dosage();
            m.col_table =
                BTreeMap::from([(bad.to_string(), vec!["a".into(), "b".into(), "c".into()])]);
            assert!(
                matches!(
                    m.to_apr_bytes(),
                    Err(CsrLayoutError::InvalidColumnFieldName(_))
                ),
                "name {bad:?} must be refused"
            );
        }
    }

    // ---- read-side refusals (partial, corrupt, truncated containers) -------

    #[test]
    fn from_apr_refuses_partial_mask_offsets_without_indices() {
        let mut t = kmer_tensors();
        t.push((TENSOR_MASK_OFFSETS, u64s(&[0, 0, 0])));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::PartialMaskTensors {
                present: TENSOR_MASK_OFFSETS,
                missing: TENSOR_MASK_COL_INDICES,
            }
        );
    }

    #[test]
    fn from_apr_refuses_partial_mask_indices_without_offsets() {
        let mut t = kmer_tensors();
        t.push((TENSOR_MASK_COL_INDICES, u32s(&[])));
        let bytes = raw_apr(Some("index=u32;value=u32;mask_index=u32"), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::PartialMaskTensors {
                present: TENSOR_MASK_COL_INDICES,
                missing: TENSOR_MASK_OFFSETS,
            }
        );
    }

    #[test]
    fn from_apr_refuses_missing_required_tensor() {
        let t: Vec<_> = kmer_tensors()
            .into_iter()
            .filter(|(n, _)| *n != TENSOR_CSR_VALUES)
            .collect();
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::MissingTensor(TENSOR_CSR_VALUES.to_string())
        );
    }

    #[test]
    fn from_apr_refuses_shape_with_wrong_byte_length() {
        let t = with(kmer_tensors(), TENSOR_CSR_SHAPE, vec![0u8; 15]);
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::UnexpectedByteLength {
                tensor: TENSOR_CSR_SHAPE.to_string(),
                expected: 16,
                actual: 15,
            }
        );
    }

    #[test]
    fn from_apr_refuses_truncated_element_payload() {
        let t = with(kmer_tensors(), TENSOR_CSR_OFFSETS, vec![0u8; 9]);
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::UnexpectedByteLength {
                tensor: TENSOR_CSR_OFFSETS.to_string(),
                expected: 16,
                actual: 9,
            }
        );
    }

    #[test]
    fn from_apr_refuses_invalid_utf8_in_column_table() {
        let mut t = kmer_tensors();
        t.push(("col.name.offsets", u64s(&[0, 1, 2, 3, 3])));
        t.push(("col.name.bytes", vec![0xFF, 0xFE, 0xFD]));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::InvalidUtf8 {
                field: "name".to_string()
            }
        );
    }

    #[test]
    fn from_apr_refuses_invalid_column_field_name_on_read() {
        let mut t = kmer_tensors();
        t.push(("col.Bad.offsets", u64s(&[0, 0, 0, 0, 0])));
        t.push(("col.Bad.bytes", vec![]));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::InvalidColumnFieldName("Bad".to_string())
        );
    }

    #[test]
    fn from_apr_refuses_column_table_with_wrong_entry_count() {
        let mut t = kmer_tensors();
        t.push(("col.name.offsets", u64s(&[0, 1])));
        t.push(("col.name.bytes", b"x".to_vec()));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::ColumnTableLengthMismatch {
                field: "name".to_string(),
                expected: 4,
                actual: 1,
            }
        );
    }

    #[test]
    fn from_apr_refuses_column_table_offsets_past_payload() {
        let mut t = kmer_tensors();
        t.push(("col.name.offsets", u64s(&[0, 1, 2, 9])));
        t.push(("col.name.bytes", b"ab".to_vec()));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert!(matches!(
            Refusal::try_read(&bytes),
            Err(CsrLayoutError::InvalidOffsets(_))
        ));
    }

    #[test]
    fn from_apr_refuses_missing_column_bytes_tensor() {
        let mut t = kmer_tensors();
        t.push(("col.name.offsets", u64s(&[0, 0, 0, 0, 0])));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::MissingTensor("col.name.bytes".to_string())
        );
    }

    #[test]
    fn from_apr_refuses_unexpected_column_tensor_name() {
        let mut t = kmer_tensors();
        t.push(("col.name", vec![0u8]));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert!(matches!(
            Refusal::try_read(&bytes),
            Err(CsrLayoutError::FormatError(_))
        ));
    }

    #[test]
    fn from_apr_refuses_index_count_disagreeing_with_offsets() {
        // offsets claims nnz = 3 but only two column indices are stored.
        let t = with(kmer_tensors(), TENSOR_CSR_COL_INDICES, u32s(&[0, 3]));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert!(matches!(
            Refusal::try_read(&bytes),
            Err(CsrLayoutError::InvalidOffsets(_))
        ));
    }

    #[test]
    fn from_apr_refuses_structurally_invalid_content() {
        // Column 9 is out of bounds for ncols 4: caught by validate() on read.
        let t = with(kmer_tensors(), TENSOR_CSR_COL_INDICES, u32s(&[0, 9, 2]));
        let bytes = raw_apr(Some(KMER_LAYOUT), &as_refs(&t));
        assert!(matches!(
            Refusal::try_read(&bytes),
            Err(CsrLayoutError::ColumnOutOfBounds { row: 0, col: 9, .. })
                | Err(CsrLayoutError::ColumnOutOfBounds { row: 1, col: 9, .. })
        ));
    }

    #[test]
    fn from_apr_refuses_mask_overlap_on_read() {
        // Row 0 observes columns {0, 2} and masks column 2.
        let t: Vec<(&'static str, Vec<u8>)> = vec![
            (TENSOR_CSR_SHAPE, shape_bytes(2, 3)),
            (TENSOR_CSR_OFFSETS, u64s(&[0, 2, 3])),
            (TENSOR_CSR_COL_INDICES, u64s(&[0, 2, 1])),
            (TENSOR_CSR_VALUES, vec![0, 2, 1]),
            (TENSOR_MASK_OFFSETS, u64s(&[0, 1, 3])),
            (TENSOR_MASK_COL_INDICES, u64s(&[2, 0, 2])),
        ];
        let bytes = raw_apr(Some("index=u64;value=u8;mask_index=u64"), &as_refs(&t));
        assert_eq!(
            Refusal::read(&bytes),
            CsrLayoutError::MaskOverlapWithValue { row: 0, col: 2 }
        );
    }

    #[test]
    fn from_apr_refuses_missing_or_garbled_layout_tag() {
        let t = kmer_tensors();
        let no_tag = raw_apr(None, &as_refs(&t));
        assert!(matches!(
            Refusal::try_read(&no_tag),
            Err(CsrLayoutError::FormatError(_))
        ));
        for bad in [
            "index=u16;value=u32",
            "value=u32",
            "index=u32;value=u32;bogus=1",
            "index=u32;value",
            "",
        ] {
            let bytes = raw_apr(Some(bad), &as_refs(&t));
            assert!(
                matches!(
                    Refusal::try_read(&bytes),
                    Err(CsrLayoutError::FormatError(_))
                ),
                "tag {bad:?} must be refused"
            );
        }
    }

    #[test]
    fn from_apr_refuses_corrupt_or_truncated_container() {
        let good = kmer_counts().to_apr_bytes().expect("bytes");
        let truncated = &good[..good.len() / 2];
        assert!(matches!(
            AprCsrMatrix::from_apr_bytes(truncated),
            Err(CsrLayoutError::FormatError(_))
        ));
        // The container checksum covers the header, not the payload, so corrupt the
        // magic: a byte the reader is guaranteed to reject.
        let mut flipped = good.clone();
        flipped[0] ^= 0xFF;
        assert!(matches!(
            AprCsrMatrix::from_apr_bytes(&flipped),
            Err(CsrLayoutError::FormatError(_))
        ));
    }

    /// Test-only adapters over the public reader so each refusal test stays one line.
    struct Refusal;

    impl Refusal {
        fn try_read(bytes: &[u8]) -> Result<AprCsrMatrix, CsrLayoutError> {
            AprCsrMatrix::from_apr_bytes(bytes)
        }

        fn read(bytes: &[u8]) -> CsrLayoutError {
            AprCsrMatrix::from_apr_bytes(bytes).expect_err("expected a refusal")
        }
    }
}
