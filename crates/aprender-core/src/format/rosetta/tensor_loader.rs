//! Reads many tensors of one model file, opening it once.

use super::FormatType;
use crate::bundle::MappedFile;
use crate::error::{AprenderError, Result};
use crate::format::dequant_ext::{decode_tensor_entry, tied_placeholder_source};
use crate::format::gguf::MappedGguf;
use crate::format::v2::{AprV2ReaderRef, TensorIndexEntry};
use crate::serialization::safetensors::MappedSafeTensors;
use std::path::{Path, PathBuf};

/// Loads tensors of one model file as f32, whatever its format.
///
/// The file is mapped and its header parsed on the first read, then kept. A header can hold
/// a 150k-entry vocabulary, so parsing it again for each of 300 tensors costs far more than
/// the tensors do.
///
/// The open is lazy, and tried again on the next read if it fails, so every error comes from
/// the same call as with [`RosettaStone::load_tensor_f32`](super::RosettaStone::load_tensor_f32).
#[derive(Debug)]
pub struct TensorLoader {
    path: PathBuf,
    opened: Option<OpenModel>,
}

impl TensorLoader {
    /// A loader for `path`. Does not touch the file.
    #[must_use]
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            opened: None,
        }
    }

    /// Load one tensor as f32, dequantizing if needed (Q4_K, Q6_K, etc.).
    ///
    /// # Errors
    ///
    /// Returns error if file cannot be read, format is unknown, or tensor not found
    pub fn load_f32(&mut self, tensor_name: &str) -> Result<Vec<f32>> {
        let model = match self.opened.take() {
            Some(model) => model,
            None => OpenModel::open(&self.path)?,
        };
        self.opened.insert(model).read_f32(tensor_name)
    }
}

/// A mapped model file with its header parsed.
#[derive(Debug)]
pub(super) enum OpenModel {
    Gguf(MappedGguf),
    SafeTensors(MappedSafeTensors),
    /// The index is copied out of `AprV2ReaderRef`, which would otherwise borrow `map`.
    Apr {
        map: MappedFile,
        data_offset: u64,
        index: Vec<TensorIndexEntry>,
    },
}

impl OpenModel {
    fn open(path: &Path) -> Result<Self> {
        match FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))? {
            FormatType::Gguf => Self::open_gguf(path),
            FormatType::SafeTensors => Self::open_safetensors(path),
            FormatType::Apr => Self::open_apr(path),
        }
    }

    pub(super) fn open_gguf(path: &Path) -> Result<Self> {
        MappedGguf::open(path).map(Self::Gguf)
    }

    pub(super) fn open_safetensors(path: &Path) -> Result<Self> {
        MappedSafeTensors::open(path)
            .map(Self::SafeTensors)
            .map_err(|e| AprenderError::FormatError {
                message: format!("SafeTensors open failed: {e}"),
            })
    }

    pub(super) fn open_apr(path: &Path) -> Result<Self> {
        // PERF (PMAT-APR-DIFF-MMAP): mmap instead of std::fs::read, so reading a few
        // tensors of an 8GB model does not copy the whole file.
        let map = MappedFile::open(path).map_err(|e| AprenderError::FormatError {
            message: format!("Cannot mmap APR file: {e}"),
        })?;
        let reader =
            AprV2ReaderRef::from_bytes(map.as_slice()).map_err(|e| AprenderError::FormatError {
                message: format!("APR parse failed: {e}"),
            })?;
        let data_offset = reader.header().data_offset;
        // A tied output matrix with 0 bytes gets the place of the embedding it stands for.
        // Any other tensor without its bytes is left out, so that reading it is an error.
        let index = reader
            .tensor_index()
            .iter()
            .filter_map(|entry| {
                if entry.size > 0 || entry.element_count() == 0 {
                    return Some(entry.clone());
                }
                let name = entry.name.clone();
                tied_placeholder_source(&reader, entry).map(|embed| TensorIndexEntry {
                    name,
                    ..embed.clone()
                })
            })
            .collect();
        Ok(Self::Apr {
            map,
            data_offset,
            index,
        })
    }

    pub(super) fn read_f32(&self, tensor_name: &str) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(file) => file
                .get_tensor_f32(tensor_name)
                .map(|(data, _shape)| data)
                .map_err(|e| AprenderError::FormatError {
                    message: format!("Failed to load GGUF tensor '{tensor_name}': {e}"),
                }),
            Self::SafeTensors(file) => {
                file.get_tensor(tensor_name)
                    .map_err(|e| AprenderError::FormatError {
                        message: format!("Failed to load SafeTensors tensor '{tensor_name}': {e}"),
                    })
            }
            Self::Apr {
                map,
                data_offset,
                index,
            } => index
                .iter()
                .find(|entry| entry.name == tensor_name)
                .and_then(|entry| decode_tensor_entry(entry, map.as_slice(), *data_offset))
                .ok_or_else(|| AprenderError::FormatError {
                    message: format!("Tensor '{tensor_name}' not found in APR file"),
                }),
        }
    }
}

#[cfg(test)]
#[path = "tensor_loader_tests.rs"]
mod tests;
