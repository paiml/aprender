//! Where part bytes come from. `Bundle::open` only ever asks a source for a named part.

use std::collections::BTreeMap;

use super::decode::BundleError;

/// A source of part bytes, addressed by manifest part name.
pub trait PartSource {
    /// The raw bytes of the named part.
    ///
    /// # Errors
    ///
    /// [`BundleError::MissingPart`] when the source has no such part.
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError>;
}

/// A reference to a source is a source, so a caller can keep ownership and still open a bundle.
impl<T: PartSource + ?Sized> PartSource for &T {
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        (**self).fetch(name)
    }
}

/// An in-memory source: part name to bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemorySource {
    parts: BTreeMap<String, Vec<u8>>,
}

impl MemorySource {
    /// A source over the given parts.
    #[must_use]
    pub fn new(parts: BTreeMap<String, Vec<u8>>) -> Self {
        Self { parts }
    }
}

impl PartSource for MemorySource {
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        self.parts
            .get(name)
            .cloned()
            .ok_or_else(|| BundleError::MissingPart { name: name.to_string() })
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod source_tests;
