//! Tensor reads for the real Qwen4-35B-A3B split GGUF set (#8892, G9 slice S1 of #8638).
//!
//! Reads one named tensor at a time from a [`Qwen4SplitReader`]: as `f32` for F32 tensors,
//! or as the still-encoded bytes behind a [`QMat`] for the quantized storage types. Every
//! refusal names the tensor it concerns.

use crate::{Error, Result};
use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
use realizar::qwen4_qmat::QMat;

/// ggml type id of F32 (fixed by the GGUF format).
const GGML_TYPE_F32: u32 = 0;

fn refuse(name: &str, why: impl std::fmt::Display) -> Error {
    Error::InvalidParameter(format!("tensor {name}: {why}"))
}

/// Read tensor `name` as `f32`. Refuses an unknown name, any ggml type other than F32, and a
/// payload whose length is not exactly its dims' F32 byte count.
pub fn read_f32(reader: &Qwen4SplitReader, name: &str) -> Result<Vec<f32>> {
    let loc = reader.locate(name).ok_or_else(|| refuse(name, "not in the split set"))?;
    if loc.qtype != GGML_TYPE_F32 {
        return Err(refuse(
            name,
            format!("unsupported dtype: ggml type id {} is not F32", loc.qtype),
        ));
    }
    let bytes = reader.read_tensor_bytes(name).map_err(|e| refuse(name, e))?;
    let elements: u64 = loc.dims.iter().product();
    if bytes.len() % 4 != 0 || u64::try_from(bytes.len()) != Ok(elements * 4) {
        return Err(refuse(
            name,
            format!("wrong byte length: {} bytes for {elements} F32 elements", bytes.len()),
        ));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Read tensor `name` as `f32`, decoding quantized storage (`F32`, `BF16`, `Q8_0`, `Q4_K`) via
/// [`QMat`] when `qtype != F32`. Refuses unknown names, unsupported dtypes, and bad byte lengths.
pub fn read_dequant_f32(reader: &Qwen4SplitReader, name: &str) -> Result<Vec<f32>> {
    let loc = reader.locate(name).ok_or_else(|| refuse(name, "not in the split set"))?;
    if loc.qtype == GGML_TYPE_F32 {
        return read_f32(reader, name);
    }
    let bytes = reader.read_tensor_bytes(name).map_err(|e| refuse(name, e))?;
    let dims2: Vec<u64> = match loc.dims.as_slice() {
        [cols] => vec![1, *cols],
        [rows, cols] => vec![*rows, *cols],
        other => {
            let cols = *other.last().unwrap_or(&1);
            let rows: u64 = other[..other.len().saturating_sub(1)].iter().product();
            vec![rows, cols]
        }
    };
    let qmat = QMat::new(name, loc.qtype, &dims2, &bytes).map_err(|e| refuse(name, e))?;
    let mut out = Vec::with_capacity(qmat.rows() * qmat.cols());
    for r in 0..qmat.rows() {
        out.extend(qmat.row(r).map_err(|e| refuse(name, e))?);
    }
    Ok(out)
}

/// Read layer `il`'s tensor in either merged or split form, dequantizing quantized dtypes to `f32`.
pub fn read_either_dequant(
    reader: &Qwen4SplitReader,
    il: usize,
    merged: &str,
    split: [&str; 2],
) -> Result<Vec<f32>> {
    let merged_name = format!("blk.{il}.{merged}");
    let split_names = split.map(|s| format!("blk.{il}.{s}"));
    let has_merged = reader.locate(&merged_name).is_some();
    let has_split = split_names.iter().any(|n| reader.locate(n).is_some());
    match (has_merged, has_split) {
        (true, true) => Err(refuse(&merged_name, "both the merged and the split form are present")),
        (true, false) => read_dequant_f32(reader, &merged_name),
        (false, _) => {
            let cols: Vec<u64> = split_names
                .iter()
                .map(|n| {
                    reader
                        .locate(n)
                        .and_then(|l| l.dims.last().copied())
                        .ok_or_else(|| refuse(n, "not in the split set"))
                })
                .collect::<Result<_>>()?;
            if cols[0] != cols[1] {
                return Err(refuse(
                    &merged_name,
                    format!("split column counts differ: {} vs {}", cols[0], cols[1]),
                ));
            }
            let mut out = read_dequant_f32(reader, &split_names[0])?;
            out.extend(read_dequant_f32(reader, &split_names[1])?);
            Ok(out)
        }
    }
}

/// The encoded bytes of one quantized tensor, with the ggml type and dims that describe them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantTensor {
    /// Tensor name, carried into every refusal.
    pub name: String,
    /// ggml type id.
    pub qtype: u32,
    /// Row-major dims, outermost first (as the split reader stores them).
    pub dims: Vec<u64>,
    /// The encoded payload, exactly as the shard stores it.
    pub bytes: Vec<u8>,
}

impl QuantTensor {
    /// A [`QMat`] over these bytes. Refuses, naming the tensor, any dtype [`QMat`] does not
    /// decode (F32, BF16, Q8_0, Q4_K) and any byte length other than the dims need.
    pub fn qmat(&self) -> Result<QMat<'_>> {
        QMat::new(&self.name, self.qtype, &self.dims, &self.bytes).map_err(Error::InvalidParameter)
    }
}

/// Read tensor `name` as its encoded bytes, for a [`QuantTensor::qmat`] view.
pub fn read_quant(reader: &Qwen4SplitReader, name: &str) -> Result<QuantTensor> {
    let loc = reader.locate(name).ok_or_else(|| refuse(name, "not in the split set"))?;
    let bytes = reader.read_tensor_bytes(name).map_err(|e| refuse(name, e))?;
    Ok(QuantTensor { name: name.to_string(), qtype: loc.qtype, dims: loc.dims.clone(), bytes })
}

/// Read layer `il`'s tensor in either storage form: the merged tensor `blk.{il}.{merged}`, or
/// the split pair `blk.{il}.{split[0]}` then `blk.{il}.{split[1]}`, concatenated row-wise
/// (row-major, so the two row blocks stack). Refuses when both forms are present, when neither
/// is, and when the split pair's column counts differ.
pub fn read_either(
    reader: &Qwen4SplitReader,
    il: usize,
    merged: &str,
    split: [&str; 2],
) -> Result<Vec<f32>> {
    let merged_name = format!("blk.{il}.{merged}");
    let split_names = split.map(|s| format!("blk.{il}.{s}"));
    let has_merged = reader.locate(&merged_name).is_some();
    let has_split = split_names.iter().any(|n| reader.locate(n).is_some());
    match (has_merged, has_split) {
        (true, true) => Err(refuse(&merged_name, "both the merged and the split form are present")),
        (true, false) => read_f32(reader, &merged_name),
        (false, _) => {
            let cols: Vec<u64> = split_names
                .iter()
                .map(|n| {
                    reader
                        .locate(n)
                        .and_then(|l| l.dims.last().copied())
                        .ok_or_else(|| refuse(n, "not in the split set"))
                })
                .collect::<Result<_>>()?;
            if cols[0] != cols[1] {
                return Err(refuse(
                    &merged_name,
                    format!("split column counts differ: {} vs {}", cols[0], cols[1]),
                ));
            }
            let mut out = read_f32(reader, &split_names[0])?;
            out.extend(read_f32(reader, &split_names[1])?);
            Ok(out)
        }
    }
}
