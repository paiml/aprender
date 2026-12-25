//! What a change is: the files that differ from BASE, the files each side has, and the crate each belongs to.

use std::collections::BTreeSet;
use std::path::Path;

/// BASE and the work tree of one repository, as lists of files relative to its root.
pub struct Change {
    /// The BASE commit.
    pub base: String,
    /// The files that differ, new files included.
    pub changed: BTreeSet<String>,
    pub head_files: Vec<String>,
    pub base_files: Vec<String>,
}

impl Change {
    /// # Errors
    /// No BASE can be found, or git cannot list the files.
    pub fn read(_root: &Path) -> Result<Self, String> {
        Ok(Self {
            base: String::new(),
            changed: BTreeSet::new(),
            head_files: Vec::new(),
            base_files: Vec::new(),
        })
    }
}

/// The folders that hold a `Cargo.toml`; `""` is the root package.
pub fn crate_dirs<'a>(_files: impl Iterator<Item = &'a String>) -> BTreeSet<String> {
    BTreeSet::new()
}

/// The crate a file belongs to: the deepest folder that holds it.
pub fn owner<'a>(_dirs: &'a BTreeSet<String>, _file: &str) -> Option<&'a str> {
    None
}

/// What the keys of a crate start with: the library's name, else the package's.
pub fn crate_name(_manifest: &str) -> Option<String> {
    None
}

#[cfg(test)]
#[path = "change_tests.rs"]
mod tests;
