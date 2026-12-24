//! A GGUF file mapped once: header parsed in place, tensors read from the map.

use super::reader::GgufReader;
use crate::bundle::MappedFile;
use crate::error::Result;
use std::path::Path;

/// An open GGUF file whose tensor payload stays on disk until a tensor is read.
///
/// [`GgufReader::from_file`] copies the whole file to the heap, which is wasted when the
/// caller wants the header or a few tensors. This runs the same parser over a memory map,
/// so the header, the tensors and every error are the same as `from_file` gives.
#[derive(Debug)]
pub struct MappedGguf {
    /// Header, metadata and tensor table. Its `data` is empty when `map` is set.
    reader: GgufReader,
    map: Option<MappedFile>,
}

impl MappedGguf {
    /// Open `path` with the default metadata allowlist, like [`GgufReader::from_file`].
    ///
    /// # Errors
    ///
    /// The same errors as [`GgufReader::from_file`].
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_keep(path.as_ref(), false)
    }

    /// Open `path` keeping every metadata key, like [`GgufReader::from_file_full`].
    ///
    /// # Errors
    ///
    /// The same errors as [`GgufReader::from_file_full`].
    pub fn open_full<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_keep(path.as_ref(), true)
    }

    fn open_keep(path: &Path, keep_all: bool) -> Result<Self> {
        let Ok(map) = MappedFile::open(path) else {
            // Not mappable (missing, a directory, a pipe): read it whole as before,
            // which also gives the error callers already know.
            let reader = if keep_all {
                GgufReader::from_file_full(path)?
            } else {
                GgufReader::from_file(path)?
            };
            return Ok(Self { reader, map: None });
        };
        let reader = GgufReader::from_slice_header(map.as_slice(), keep_all)?;
        Ok(Self {
            reader,
            map: Some(map),
        })
    }

    /// The parsed header. Read tensors through [`Self::get_tensor_f32`], not through this.
    #[must_use]
    pub fn reader(&self) -> &GgufReader {
        &self.reader
    }

    /// Give up the map and keep the parsed header.
    #[must_use]
    pub fn into_reader(self) -> GgufReader {
        self.reader
    }

    /// The bytes of the whole file.
    #[must_use]
    pub fn raw(&self) -> &[u8] {
        self.map
            .as_ref()
            .map_or(self.reader.data.as_slice(), MappedFile::as_slice)
    }

    /// Extract one tensor as F32, dequantizing if needed.
    ///
    /// # Errors
    ///
    /// The same errors as [`GgufReader::get_tensor_f32`].
    pub fn get_tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.reader.get_tensor_f32_from_slice(name, self.raw())
    }
}

#[cfg(test)]
#[path = "mapped_tests.rs"]
mod tests;
