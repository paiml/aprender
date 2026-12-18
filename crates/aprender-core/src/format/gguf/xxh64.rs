//! Zero-dependency XXH64 and Rayon-parallel mmap GGUF tensor hashing (Q4-VERB-02a).

use std::path::Path;

use crate::bundle::MappedFile;
use crate::error::{AprenderError, Result};
use crate::format::gguf::reader::{GgufReader, MAX_TENSOR_ELEMENTS};

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
fn round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(P2))
        .rotate_left(31)
        .wrapping_mul(P1)
}

/// XXH64 digest matching `llama-gguf-hash --xxh64` (Yann Collet specification).
#[must_use]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let mut rem = data;
    let mut h = if rem.len() >= 32 {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        while rem.len() >= 32 {
            for (i, lane) in v.iter_mut().enumerate() {
                *lane = round(*lane, le64(&rem[i * 8..i * 8 + 8]));
            }
            rem = &rem[32..];
        }
        let acc = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
        v.into_iter().fold(acc, |a, val| {
            (a ^ round(0, val)).wrapping_mul(P1).wrapping_add(P4)
        })
    } else {
        seed.wrapping_add(P5)
    }
    .wrapping_add(data.len() as u64);

    while rem.len() >= 8 {
        h = (h ^ round(0, le64(rem)))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
        rem = &rem[8..];
    }
    if rem.len() >= 4 {
        let v = u64::from(u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]));
        h = (h ^ v.wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        rem = &rem[4..];
    }
    for &b in rem {
        h = (h ^ u64::from(b).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    h = (h ^ (h >> 33)).wrapping_mul(P2);
    h = (h ^ (h >> 29)).wrapping_mul(P3);
    h ^ (h >> 32)
}

/// Per-tensor XXH64 digest from `hash_gguf_tensors_xxh64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorHash {
    pub name: String,
    pub file_offset: u64,
    pub size_bytes: u64,
    pub xxh64: u64,
}

/// Validate GGUF header tensor count, `MAX_TENSOR_ELEMENTS`, and full extent bounds.
pub fn validate_gguf_header_bounds(
    reader: &GgufReader,
    file_size: u64,
) -> Result<Vec<(String, u64, u64)>> {
    let err = |message: String| AprenderError::FormatError { message };
    if reader.tensors.len() < reader.tensor_count as usize {
        return Err(err(format!(
            "Truncated GGUF: {} < {} tensors",
            reader.tensors.len(),
            reader.tensor_count
        )));
    }
    let mut out = Vec::with_capacity(reader.tensors.len());
    for m in &reader.tensors {
        let n = m
            .dims
            .iter()
            .try_fold(1usize, |a, &d| {
                usize::try_from(d).ok().and_then(|x| a.checked_mul(x))
            })
            .ok_or_else(|| err(format!("Tensor '{}' shape overflow", m.name)))?;
        if n > MAX_TENSOR_ELEMENTS {
            return Err(err(format!(
                "Tensor '{}' has {n} elements > {MAX_TENSOR_ELEMENTS}",
                m.name
            )));
        }
        let gt = trueno_quant::GgmlType::try_from_id(m.dtype).map_err(|e| {
            err(format!(
                "Tensor '{}' unsupported dtype {}: {e}",
                m.name, m.dtype
            ))
        })?;
        let size = ((n / gt.block_size()) as u64)
            .checked_mul(gt.block_bytes() as u64)
            .ok_or_else(|| err(format!("Tensor '{}' size overflow", m.name)))?;
        let start = (reader.data_offset as u64)
            .checked_add(m.offset)
            .ok_or_else(|| err(format!("Tensor '{}' offset overflow", m.name)))?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| err(format!("Tensor '{}' end overflow", m.name)))?;
        if end > file_size {
            return Err(err(format!(
                "Truncated GGUF: tensor '{}' bytes {start}..{end} > {file_size}",
                m.name
            )));
        }
        out.push((m.name.clone(), start, size));
    }
    Ok(out)
}

/// Compute per-tensor XXH64 digests in parallel over mmap with zero full-file heap allocation.
pub fn hash_gguf_tensors_xxh64<P: AsRef<Path>>(path: P) -> Result<Vec<GgufTensorHash>> {
    let path = path.as_ref();
    let file_size = std::fs::metadata(path).map_err(AprenderError::Io)?.len();
    let extents = validate_gguf_header_bounds(&GgufReader::from_file_header(path)?, file_size)?;
    let mapped = MappedFile::open(path)?;
    #[cfg(unix)]
    let _ = mapped.advise_sequential();
    let bytes = mapped.as_slice();
    let one = |(name, file_offset, size_bytes): (String, u64, u64)| -> Result<GgufTensorHash> {
        let s = usize::try_from(file_offset).map_err(|_| AprenderError::FormatError {
            message: format!("Tensor '{name}' offset exceeds usize"),
        })?;
        let e = s + size_bytes as usize;
        Ok(GgufTensorHash {
            name,
            file_offset,
            size_bytes,
            xxh64: xxh64(&bytes[s..e], 0),
        })
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        extents.into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        extents.into_iter().map(one).collect()
    }
}

#[cfg(test)]
#[path = "xxh64_tests.rs"]
mod xxh64_tests;
